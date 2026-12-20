# HGSSE

HGSSE scans aligned sequence data (genotypes, DNA or protein alignments, any samples × sites
matrix) for **k-way interactions** between sites, for k = 2 to 6. It counts every
candidate set of k sites that fits a user-specified geometry, called a *topology*, and
scores each one with a likelihood-ratio statistic for a k-way interaction. The scores are
calibrated: you get analytic and exact p-values, multiple-testing corrections over the
exact number of candidates, and empirical-null diagnostics. The scan is exhaustive. It does
no sampling and no heuristic pruning that could change the result. It runs on CPU cores
(OpenMP) or on an NVIDIA GPU (CUDA), and both return the identical hit list.

HGSSE is a core module: a Python package with a C++/CUDA engine, meant to sit underneath
downstream bioinformatics tools. It reads a numeric or character matrix and returns hits as
NumPy arrays, Arrow tables or Parquet files. It does not read VCF or FASTA, and it does not
interpret hits biologically. It groups LD echoes of a hit by locus distance
(`Hits.clump`), checks binary hits of multi-symbol data against the original symbols
(`hgsse.hits.verify`, with a pre-flight `Dataset.alphabet_report()`), and has sample hygiene
helpers (`hgsse.samples`: duplicates, relatedness, identity clusters, alignment cleaning).

- Statistics and their limits: [docs/STATISTICS.md](docs/STATISTICS.md)
- API reference: [docs/API.md](docs/API.md)
- Examples: [examples/](examples/)

## Install and build

Requirements: Python ≥ 3.10, a C++20 compiler with OpenMP, CMake ≥ 3.26 and Ninja (both are
pip-installable), `numpy`, `scipy`, `nanobind` and `scikit-build-core`. `pyarrow` is optional
and only needed for Arrow/Parquet export. CUDA is also optional: the CUDA backend is built
when a CUDA toolkit (developed with 12.9) and an NVIDIA GPU are present.

Development build, from the repository root:

```bash
python -m venv .venv
.venv/bin/pip install numpy scipy pytest cmake ninja nanobind scikit-build-core pyarrow
scripts/build.sh            # builds into build/, copies hgsse/_core*.so into python/hgsse/
scripts/test.sh             # build + full pytest suite (scripts/test.sh -m "not slow" skips long tests)
```

`scripts/build.sh` looks for `nvcc` under `/usr/local/cuda*`. Set `HGSSE_CUDA=OFF` to build
CPU-only, `HGSSE_CUDA=ON` to fail if CUDA is not found, or `CUDACXX=/path/to/nvcc` to pick a
compiler. In the development layout, put `python/` on `PYTHONPATH` (pytest does this
automatically) or run scripts the way `examples/` does.

Wheel or regular install, via scikit-build-core:

```bash
pip install .                                   # CUDA if available (HGSSE_CUDA=AUTO)
pip install . -C cmake.define.HGSSE_CUDA=OFF    # CPU only
```

The C++ code is compiled with `-march=native` by default, so a binary built on one machine
may not run on an older CPU. Configure with `-DHGSSE_NATIVE=OFF`
(`-C cmake.define.HGSSE_NATIVE=OFF` for pip) to build a portable binary.

Check what was built:

```python
import hgsse
hgsse.core_available(), hgsse.has_cuda()     # compiled extension present? CUDA compiled in?
from hgsse.scan_cuda import cuda_usable
cuda_usable()                                # CUDA compiled in and a device present?
```

## Quick start

The following is an excerpt of [examples/quickstart.py](examples/quickstart.py), which the
test suite runs. It takes about a second on a CPU.

```python
import numpy as np
import hgsse
from hgsse import synth

# 2000 samples x 300 biallelic sites with linkage disequilibrium (LD), and a 3-way
# interaction planted at sites 120, 123, 127 (frequencies and pairwise tables unchanged).
X, _ = synth.binary_ld(M=2000, L=300, maf=(0.2, 0.5), rho=0.4, seed=1)
X, plant = synth.plant_xor(X, loci=(120, 123, 127), eps=0.25, rng=np.random.default_rng(2),
                           eps_mode="added", parity="auto")

ds = hgsse.Dataset.from_numpy(X, alphabet="binary", reduction="native", min_maf=0.05)
topo = hgsse.Topology.window(k=3, W=10)      # every 3 sites with span (last - first) <= 10
res = hgsse.scan(ds, topo, metric="g2", top_k=20, histogram=True)   # device="auto" (default)

hits = res.hits
print(res.n_evaluated, res.lambda_gc)          # 13170 candidates, lambda_gc ~ 1.0
print(hits.orig_pos[0], hits.g2[0], hits.log10_p_bonf[0])   # [120 123 127]  190.3  -38.4
res.to_parquet("hits.parquet")                 # needs pyarrow
```

The top hit is the planted triple (Bonferroni-adjusted p ≈ 10⁻³⁸). Hits 2 to 5 are triples
that share two of its sites and replace the third with a neighbour in LD with it: *LD
echoes* of the true signal (see [Limitations](#status-and-limitations)).

[examples/split_long_range.py](examples/split_long_range.py) finds a 4-way interaction
between two pairs of sites about 900 or 3600 loci apart. It uses a split topology chosen by
the auto-tuner.

## Concepts

### Samples, loci, channels and columns

The input is a matrix with **M samples** (rows) by **N sites** (columns). Each site is
reduced to one or more binary **channels**. A channel is a 0/1 indicator per sample, for
example "carries the minor allele". After filtering, the surviving sites are the
**loci**, numbered `0 .. L-1` in input order. `ds.orig_pos[l]` gives the input column of
locus `l`. Every locus has the same number of channels `c`, and the packed matrix has one
bit-column per (locus, channel) pair: **column** `= locus * c + channel`. Topologies are
defined in locus units. A candidate picks k distinct loci and one channel at each.

### Alphabets and reductions

`Dataset.from_numpy(seq, alphabet, reduction, ...)` takes integer codes, single characters,
or a list of equal-length strings.

| `alphabet` | symbols |
|---|---|
| `"binary"` | 0, 1 |
| `"DNA"` | A C G T (case-insensitive, U = T) |
| `"protein"` | the 20 amino acids |
| a list of symbols | your own |

| `reduction` | channels per locus `c` | bit 1 means |
|---|---|---|
| `"native"` | 1 | symbol 1 (binary alphabets only) |
| `"major_minor"` | 1 | not the locus's most common symbol |
| `"R/Y"`, `"S/W"`, `"M/K"` | 1 | Y = {C,T}, W = {A,T}, K = {G,T} (DNA only) |
| `"physicochemical"` | 1 | symbol in a user-given class (`classes=`) |
| `"onehot"` | \|alphabet\| (+1) | one channel per symbol |
| `"auto"` | | chosen by a power rule (see [API](docs/API.md#datasetfrom_numpy)) |

Binary reductions merge symbols into two classes. This loses information and can create or
hide interactions; see [STATISTICS.md](docs/STATISTICS.md#alphabet-reduction). One-hot keeps
everything, but it multiplies the number of candidates by `c^k`, and for biallelic sites the
complementary channels duplicate tests.

**Frequency filter.** A channel is *valid* if `min_maf <= freq <= 1 - min_maf`. Candidates
that touch an invalid column are skipped and counted separately. With `compact=True` (the
default), loci with no valid channel are dropped. With `compact=False` every input site is
kept, so locus distances equal input distances.

**Missing data** (any symbol outside the alphabet, such as `-`, `N` or `X`) is handled by
the `missing=` policy:

| `missing` | effect |
|---|---|
| `"error"` (default) | raise |
| `"major"` | impute the locus's major symbol |
| `"symbol"` | treat missing as its own symbol: it joins class 1 under `major_minor` and becomes an extra channel under `onehot` |
| `"drop_site"` | invalidate loci with more than `max_missing` missing, impute the rest |

Imputation biases tables towards the major symbol. Use it only when missingness is rare.

### Topologies and candidate counts

A **topology** is an ordered list of 1 to 3 **blocks**, with k = 2..6 sites in total. Each
block has a *pattern table*: the allowed offsets of its sites from the block's first site
(its *anchor*). Consecutive blocks are separated by an outer gap
`gap_min <= anchor_next - last_site_previous <= gap_max`.

| builder | candidates |
|---|---|
| `Topology.window(k, W, g_max=None)` | every k loci with span `last - first <= W` and, optionally, every adjacent gap `<= g_max` |
| `Topology.split(blocks=(2, 2), inner_w=20, gap_min=1, gap_max=None)` | blocks of the given sizes, each a window of width `inner_w`, separated by the outer gap (`gap_max=None` is unbounded) |
| `Topology.dilated(k, W_local, stride, W_far)` | one block whose offsets come from `{1..W_local} ∪ {stride, 2·stride, .. <= W_far}` |
| `Topology.from_patterns(patterns, gaps)` | explicit pattern tables |

`topo.count(L, c)` returns the **exact** number of candidates for `L` loci and `c` channels,
computed without enumerating them. A scan reports `n_evaluated` (valid candidates scored)
plus `n_skipped_invalid` (candidates touching an invalid column), and the two add up to
`topo.count(ds.L, ds.c)`. Bonferroni and Benjamini–Hochberg use `n_evaluated`, the exact
number of tests performed. Each candidate has a unique 64-bit **rank** in a fixed canonical
order (anchor, pattern, gap, channel combination), which is used for tie-breaking and for
reproducibility.

The window size matters a great deal. A k-window of width W has about `L · C(W, k−1)`
candidates. Split topologies reach long distances without enumerating everything in
between: a 2+2 split with `inner_w=15` and unbounded outer gap over L = 10 000 loci has
1.1·10¹⁰ candidates, while there are 4.2·10¹⁴ sets of 4 loci in total.

### Metrics

| `metric` | score | use |
|---|---|---|
| `"g2"` (default) | the likelihood-ratio statistic `G²` for a k-way interaction in the log-linear model; χ²₁ under the null whatever the lower-order structure (LD, frequencies) | primary; calibrated |
| `"coinfo"` | \|co-information\| in bits | descriptive only; large under plain LD |
| `"parity"` | \|Walsh coefficient\| = \|1 − 2·P(XOR of the k bits = 1)\| | fastest raw screen; confounded by allele frequencies |

Every hit is annotated with all three, plus `delta` (the size and direction of the
interaction in samples), signed `z`, the 2^k cell table, the asymptotic and exact p-values
and their adjustments. [STATISTICS.md](docs/STATISTICS.md) explains what each one means
and when to trust it.

**Group contrast.** `hgsse.scan(ds, topo, contrast=labels)` asks instead whether a k-way
term *differs* between groups of samples (selected vs reference library, cases vs
controls): `g2_contrast` tests one k-way term shared by all groups against one per group,
with every lower-order term free per group (and per stratum with `strata=`). Hits carry
`theta_<group>` / `g2_<group>` per group, `theta_diff` and `z_contrast` for two groups, and
an exact conditional p for two groups without strata
([STATISTICS.md](docs/STATISTICS.md#group-contrast-contrast),
[examples/contrast_groups.py](examples/contrast_groups.py)).
Adding `fwer="permutation"` (with `n_perm`, `perm_seed`) also computes a Westfall–Young
family-wise threshold by re-scanning with the labels permuted (within strata), giving a
per-hit `log10_p_wy` and `result.wy_threshold(alpha)`. On densely linked data it is much
looser than Bonferroni (about 20× on the yeast cross at 5,000 markers); it is offered for
contrasts only
([STATISTICS.md](docs/STATISTICS.md#permutation-threshold-fwerpermutation-contrast-only)).

### Top-K semantics

A scan keeps the `top_k` highest scores (only scores `>= min_score`, if you give one). Ties
are broken by ascending rank, and the output is sorted by (score descending, rank
ascending). The result is deterministic: it does not depend on thread count or device.
`top_k=0` with `histogram=True` gives only the distribution of scores. The optional
**histogram** counts every evaluated candidate in 482 bins (signed z for g2, the score for
the other metrics). It is the basis of `lambda_gc` and of the local empirical null.

### CPU, GPU and the identity guarantee

`hgsse.scan`, `hgsse.scan.scan_bits` and `hgsse.auto_tune` take `device="auto"` (the
default), `"cpu"` or `"cuda"`. `"auto"` uses the GPU when CUDA is usable, the requested
combination runs there, and the GPU is expected to be faster: from the tuner's measured
throughput for the mode when available, otherwise from the candidate count (the GPU has a
fixed cost of about 15 ms per scan, so it pays from about 4·10⁶ candidates for top-K scans
at k ≥ 3, 10⁷ at k = 2, 1.5·10⁶ with a histogram, fewer with sample strata;
`hgsse.scan.AUTO_GPU_MIN_CANDIDATES`, measured in [bench/RESULTS.md](bench/RESULTS.md)). A
tuned profile's device is honoured. CPU-only combinations (complete-case counting,
`path="simple"`, a histogram with more than 64 counted sample strata, a local null with
more than 31 span edges; `hgsse.scan.device_capabilities()` lists them) run on the CPU,
with a one-line `hgsse.scan.DeviceFallbackWarning` when the GPU would otherwise have been
used; an explicit `device="cuda"` still raises for them. The device used and the reason are
in `res.device`, `res.device_reason` and the Parquet metadata (`device`,
`device_requested`, `device_reason`). Without CUDA everything runs on the CPU, as before.
**Hits are identical on both devices; g2 histograms, and therefore `lambda_gc`,
`lambda_q95` and the local null, agree only to the tolerance below.** Pass `device="cpu"`
when you need bit-identical histograms across machines.

Working practice: new statistics are built and validated on the CPU first; a GPU port
follows only when a regime needs it. The GPU pays off on large top-K scans (9.5–41× at
k = 3–4 and 6–14× at k = 5 at 10⁹ candidates) and little on small-L data such as protein
alignments, where `"auto"` picks the CPU.

`device="cuda"` returns **exactly** the CPU result: the same ranks, loci, columns and
`n_evaluated`, and bit-identical double-precision scores, in the same order. The GPU counts
exact integer tables and screens candidates with a certified float32 upper bound on G²
(exact double values for coinfo and parity). Every candidate that could enter the top-K is
then recounted and rescored on the CPU in double precision. The test suite checks this
identity for k = 2..6, every metric, onehot data with invalid columns, single- and
multi-block topologies, and forced buffer-overflow paths.

Some byproducts are not bit-identical. The g2 **histogram** from the GPU bins a float32 z,
so a candidate within about 10⁻⁴ of a bin edge can land in the neighbouring bin. In a
1.1·10⁸-candidate scan (k = 4, M = 1024), 202 candidates (2·10⁻⁶) moved, and `lambda_gc`
differed by 1.5·10⁻⁷ relative. The tests allow 10⁻³ relative for `lambda_gc` and for the
local null's per-hit values. The coinfo and parity histograms, and the count of
unidentifiable tables, are exact.

### Calibration in one paragraph

Each hit carries `log10_p` (asymptotic χ²₁), `log10_p_exact` (exact conditional test),
Bonferroni-adjusted versions of both, and a Benjamini–Hochberg q-value. All p-values are
stored as `log10 p` so that values below 10⁻³⁰⁸ stay representable. With `histogram=True`
you also get the genomic-control inflation factor `lambda_gc` and `log10_p_gc`. With
`local_null=True` you get a stratified local empirical null (`lambda_local`,
`log10_p_local`), and with `null="block_permute"` on split topologies a permutation-based
empirical FDR. `hgsse.calibrate.twin_background` (or `res.twins()`) draws a matched local
background of shifted, frequency-matched "twin" tuples for each target. It provides an
aggregate test (primary statistic `z_rank`) for pre-specified target sets and a pooled-twin
λ for hits ([example](examples/twins_aggregate.py)). Twins calibrate regional site effects;
they are not a null for hits found inside LD and do not fix pooled ancestry (use sample
strata, with hierarchical labels such as `{"region": ..., "population": ...}` when there
are many small groups). Read [STATISTICS.md](docs/STATISTICS.md) before relying on any of these for
real data. In particular, χ²₁ is anti-conservative when cells are sparse, and population
structure is controlled only by sample strata you supply. What each treatment does on real
data is summarised in [validation/results/SUMMARY.md](validation/results/SUMMARY.md).

### Auto-tuner

`hgsse.auto_tune(ds, budget_minutes, device="auto")` measures LD decay and device
throughput, enumerates window, split and dilated configurations, and computes exact
candidate counts and a power check (expected smallest cell, detectable effect at the
Bonferroni threshold). It returns a `Portfolio` of named profiles that fit the time budget.
With `device="auto"` each profile is calibrated on the device it will run on (the faster
of the measured CPU and GPU rates for its size) and stores it in `Profile.device`. Pass
`hgsse.scan(ds, profile=portfolio["name"])` to use one; the scan runs on the profile's
device. The dataset summary includes the pre-flight alphabet report.

### Budget allocator

`hgsse.allocate(ds, budget_minutes)` spends a budget on a *set* of scans: it secures the
cheapest powered scan of every (order, block shape), spends the rest by marginal gain in
testable candidates per second, and tests the whole plan at one family-wise level
(weighted Bonferroni over testable counts, exact p-values). Power and the Bonferroni count
come from testable candidates (sampled), costs from benchmarks on the dataset in the
plan's mode (strata, complete-case, histogram, local null, device). The plan lists what it
leaves out and why; `plan.run(ds)` returns one combined hit table with a plan-level
adjusted p per hit, and `hgsse.allocator.marginal_return` shows what each doubling of the
budget buys. See [docs/API.md](docs/API.md#budget-allocator-hgsseallocator-m8).

### Binary reductions of multi-symbol data

A binary reduction (`major_minor`, `R/Y`, `physicochemical`, ...) collapses each locus to
two classes. When most loci carry three or more symbols, `Dataset.from_numpy` warns
(`hgsse.dataset.AlphabetWarning`; `ds.alphabet_report()` has the per-locus numbers), because
a binary hit can then be a mixture of minor symbols rather than an interaction.
`hgsse.hits.verify(hits, seq, ds)` (or `hits.verify(seq, ds)`) rechecks hits from the
original symbols: the k-way test of the dominant-pair sub-table (the commonest symbol of each
class per site; `dp_*` columns) and an omnibus test of the k-way term on the table of the
active symbols (samples with rarer symbols dropped, not merged; χ² and parametric-bootstrap
p-values, `omnibus_*`). `onehot` is not a way around this: a one-hot channel ("this symbol
versus the rest") is itself a merge at a site with three or more symbols, so pairwise
structure alone produces k ≥ 3 one-hot hits on such data, and `verify` is the standard
follow-up for them (docs/STATISTICS.md, "One-hot channels are merges too"). With
`reduction="onehot"`, channels that are exact complements of another channel of their locus
(both symbols of a biallelic site) are dropped at ingestion, so each test and each hit
appears once.

## Performance

Measured on an RTX 4070 (12 GB) under WSL2 and a 24-thread Ryzen 9 7900X, on uncorrelated
synthetic binary data with window topologies (`bench/bench_gpu.py`; full table in
[bench/RESULTS.md](bench/RESULTS.md)). The rates are candidate evaluations per second,
end to end (upload, all kernel launches, host rescoring), for scans of 1–5·10⁹ candidates.

| k | M | g2, top-K only | g2 with histogram | parity | CPU g2 top-K (24 threads) |
|---|---|---|---|---|---|
| 3 | 1024 | 8.1·10⁹ | 4.1·10⁹ | 1.2·10¹⁰ | 2.0·10⁸ |
| 4 | 1024 | 3.7·10⁹ | 1.0·10⁹ | 1.1·10¹⁰ | 1.5·10⁸ |
| 5 | 1024 | 1.1·10⁹ | 2.0·10⁸ | 9.0·10⁹ | 7.4·10⁷ |
| 4 | 4096 | 1.2·10⁹ | 8.5·10⁸ | 4.1·10⁹ | 1.2·10⁸ |

- A 2+2 split scan of L = 10 000 loci, M = 1024, `inner_w=15` and unbounded outer gap
  (1.1·10¹⁰ candidates) takes 3.05 s on the GPU and recovers a planted interaction whose
  two pairs are 6000 loci apart at rank 1.
- GPU/CPU speed ratios are 6× to 50×. Cost grows with M (word count) and steeply with k:
  each candidate costs 2^(k−1) AND+popcount operations per 32 samples.
- Requesting a g2 histogram (and hence `lambda_gc` or the local null) is much slower at
  k ≥ 4, because every candidate then needs a full float solve: 3.6× slower at k = 4 and
  5.3× at k = 5 on the GPU. The stratified histogram of the local null costs a further ~7 % on
  the GPU (9.6·10⁸ vs 1.04·10⁹ evaluations/s at k = 4, M = 1024).
- `coinfo` is evaluated in double precision on the GPU so that it can be bit-identical, and
  the RTX 4070 has slow FP64: about 1·10⁹ evaluations/s at k = 4.
- k = 5 and 6 kernels are limited by register pressure (k = 6 spills).

The tuner's throughput calibration is end to end and was within 0.8–1.1× of the measured
rate of 2–24 s scans for k = 3, 4, 5 at M = 1024 and 2000.

## Status and limitations

HGSSE is version 0.1.0. The engine, calibration, tuner and export are complete and tested
(`scripts/test.sh`: about 1,100 tests, about six minutes).

- **Real-data validation.** Twenty-six validation regimes (human LD and structure, a neutral
  coalescent null, yeast relatedness, HGDP missingness and batch, gapped and phylogenetic
  protein alignments, HIV isolates, SELEX, combinatorial libraries, GB1, k-twins, the budget
  allocator, the synthetic gates of the exact stratified p, full Tarone and the contrast
  exact p, higher-order positive controls, and a head-to-head with PLINK and BitEpi) are run
  by `validation/run_all.py`; the cross-regime table, the recommended treatment per regime and
  what the engine can and cannot claim are in
  [validation/results/SUMMARY.md](validation/results/SUMMARY.md). Data sources are listed in
  [docs/VALIDATION_DATA.md](docs/VALIDATION_DATA.md).
- **Population structure needs sample strata.** Mixtures of subpopulations inflate g2 at
  every order when blocks carry LD (pooled 1000 Genomes continents: λ_q95 15.5 / 4.46 / 2.0
  at k = 2 / 3 / 4). The site-side local null corrects the bulk but not the Bonferroni tail;
  `strata=` with population labels (or k-means clusters on PCs) restores calibration. See
  [STATISTICS.md](docs/STATISTICS.md#population-structure).
- **Sparse tables.** χ²₁ p-values are anti-conservative at high k with modest M (7.1 %
  rejections at nominal 5 % for k = 4, M = 500). Use the exact p-value or the local null.
- **LD echoes.** Tuples that share most sites with a true hit and swap one for an LD
  neighbour also score highly. `hits.clump(distance)` marks them (greedy, by locus index
  distance); mapping index hits to genes or loci is left to downstream tools.
- **Samples are assumed independent.** The engine has no kinship or phylogenetic
  correction. Collapse duplicates, keep one sample per related group, and use identity
  clusters as a filter or as strata for alignments (`hgsse.samples`; see
  [STATISTICS.md](docs/STATISTICS.md#related-samples-and-phylogeny)).
- **Not implemented:** lossless multi-allelic (4^k cell) tables; float pre-screening for
  `coinfo` on the GPU; VCF/FASTA readers.
- The GPU needs the whole bit matrix in device memory, with L and M below 2³⁰.

## License

MIT; see [LICENSE](LICENSE).
