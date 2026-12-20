# Investigation: a native multi-level table statistic per position tuple

Status: investigation only. The engine (`src/`, `python/hgsse/`) is unchanged. Code is in
`validation/investigations/table_kernel/`; raw numbers are in its `results/*.jsonl`.
Branch base: `f9a971f`.

## Question and short answer

HGSSE tests each position tuple by running one 1-df log-linear test per *channel* tuple. On
0/1/2 genotypes with one-hot channels, a SNP triple becomes 27 tests, each on a 2×2×2 table
(×2 groups with `contrast=`). Competitors (BitEpi, MPI3SNP, Fiuncho, PLINK) instead build
**one** 3^k (×case/control) table per SNP tuple and compute one statistic. In the M14
head-to-head, HGSSE's CPU path was behind PLINK at pairs and behind BitEpi at k = 3 on
genotype data. This note asks whether HGSSE should gain a table-level statistic as an option.

**Recommendation: build it as an opt-in omnibus statistic, CPU first.** The statistic is
the (c−1)^k-df likelihood-ratio test of the k-way (or, with `contrast=`, the (k+1)-way
site×group) log-linear term, given every lower-order margin. It is computed from one c^k
table per tuple, screened with a closed-form bound, and fitted by IPF only for the rare
tuples that pass the screen. **Do not** build shared-table counting under the existing 1-df
tests: it gave no measurable speed-up.

### Headline numbers

All rates are measured at 6 threads on a shared machine (load average 7–18; see the speed
section).

**Speed, GAMETES 1000 SNPs, 0/1/2 genotypes (c = 3), contrast:**

| Order | Table + omnibus prototype | HGSSE CPU today, same session | Speed-up | BitEpi (M14) |
|---|---|---|---|---|
| k = 2 | 3.0–3.2e7 tuples/s | 2.8–3.0e6 (engine-only 4.7–5.5e6) | 6–11× | 8.8e5 |
| k = 3 | 1.7–2.3e7 tuples/s | 1.5–1.6e6 | 10–15× | 8.7e6 |
| k = 4 (100 SNPs) | 2.3–2.8e6 tuples/s | 3.5–4.5e5 | 6× | not run |

- At k = 2, PLINK `--fast-epistasis` / BOOST ran at 1.6e7 in M14.
- At k = 3 the prototype is about 2–2.5× faster than BitEpi's M14 rate.

**Speed, binary haploid yeast (c = 2):** the omnibus test *is* the existing 1-df test, so
any difference comes only from the cheaper screen.

| Order | Prototype vs engine |
|---|---|
| k = 2 | 1.9× faster |
| k = 3 | 1.0× (same) |
| k = 4 | 1.2× faster |

**Power, at matched family-wise error over all triples of 1,000 SNPs** (or all pairs of
10,000):

- **Omnibus wins** on effects spread over allele combinations (additive×additive×additive,
  common alleles): the one-hot tests need a 17–24 % larger effect, i.e. 1.36–1.53× the
  sample size. With one rare site the gap shrinks to 0–10 %.
- **One-hot channels win** on effects that sit on one genotype combination or one channel
  combination (single cell, parity of heterozygotes, dominant/recessive mixes): the omnibus
  needs a 4–11 % larger effect, i.e. 1.1–1.25× the sample size.
- **Both have no power** at M = 2,000 for rare single cells.

**Calibration:**

- The omnibus test is immune to an artefact we found in the one-hot tests. When the true
  model has only pairwise (site×site×phenotype) epistasis and no 3-way term, the one-hot
  channel tests reject at **6.7–21×** the nominal rate at p < 10⁻³ once M ≥ 20,000–100,000.
- The omnibus test's own weaknesses:
  - It has no exact conditional p-value and no full Tarone.
  - Its χ²_df p is slightly liberal in the tail at M = 2,000 with common alleles: 3.5× at
    10⁻⁴.
  - It is very conservative with rare alleles.
  - At k = 4 on c = 3 data with M ≈ 2,000 the c^k table is too sparse for it to have power.

## A. What the competitors actually do

The sources are the archives in `hgsse_pub_data/tool_*`, unpacked read-only into
`validation/cache/table_kernel_src/`. File:line citations refer to those trees.

### Summary table

| Tool | Data layout | AND+popcount per k=2 / k=3 tuple (per class) | Derived cells | Statistic | Omnibus or pure interaction | p-value |
|---|---|---|---|---|---|---|
| BitEpi | one byte per sample (2-bit genotype); k−1 pre-shifted copies; case/control arrays | 0 / 0: ORs the shifted copies into a 2k-bit code and histograms the bytes (N increments per tuple, `BitEpi.cpp:1992-2056`) | none | β = weighted Gini purity of the 3^k×2 table (`:2072-2090`); α = β_k − max over (k−1)-subsets β_{k−1} (`:2215`, `:2299`, `:2385`) | β is omnibus; α subtracts only the best subset, is ≥ 0, and is positive with main effects alone | none in C++; `Pvalue.py` fits a distribution to per-tuple phenotype permutations; no multiplicity control |
| MPI3SNP | 3 explicit planes per SNP (g = 0, 1, 2), split by class, 32-bit, software popcount (`Dataset.cpp:90-145`) | 9 / 27; the pair's 9 AND planes are cached and reused for every third SNP (`cpu/MutualInformation.cpp:165-439`) | none | MI(X;Y) of the 27×2 table (`:441-466`); GPU option: interaction information with clipped pair terms (`.cu:1792`) | MI omnibus; IG a synergy measure, not the log-linear term | none (top N) |
| Fiuncho | 3 planes per SNP, split by class, 64-bit, AVX2 / AVX-512 / VPOPCNTDQ | 9 / 27 / 81; the (k−1)-prefix planes are materialised once per prefix (`ThreadedSearch.h:103-126`, `gt_popcnt.cpp:4-35`) | none | MI (`mi_compute.cpp:16-41`) | omnibus | none (top N) |
| PLINK 1.9 `--fast-epistasis` | 3 planes, missing = all-zero, split by class with a no-missing flag, SSE2 (`plink_ld.c:2810-2890`) | 4 per class if neither SNP has missing calls; 6 if one has; 9 if both (`:3023-3174`) | yes: 5 of the 9 cells come from per-SNP totals (`:3936-3941`) | default: Ueki–Cordell allelic log-OR difference, case vs control, 1 df (`:3464-3535`); `boost`: Kirkwood screen, then IPF G² of [AB][AY][BY], 4 df (`:3537-3768`) | pure interaction (both) | asymptotic only; no correction |
| SNPInt-GPU | 2-bit packed, one GPU thread per tuple | 0 / 0 (per-sample counter increments, `GPUKernels.cu:364-491`) | marginals summed from the table | MI, IG, BOOST/log-linear (4 df), logistic Wald (1 df) | MI omnibus; BOOST, log-linear and logistic pure interaction | asymptotic for BOOST, log-linear and logistic |

### Notes on the table

- **Only PLINK derives cells by subtraction, and only for pairs.** No tool derives the
  genotype-0 plane or uses lower-order caches at k ≥ 3.
- **Only PLINK BOOST and SNPInt-GPU's log-linear test compute the same thing as an HGSSE
  omnibus**, a pure interaction LR test from the table, and only at k = 2.
- **Verified:** our Python omnibus reproduces PLINK BOOST's M14 Bonferroni log10 p on all
  six GAMETES planted pairs to the third decimal:

  | Our omnibus | PLINK BOOST (M14) |
  |---|---|
  | −58.877 | −58.877 |
  | −179.785 | −179.785 |
  | −45.949 | −45.949 |
  | −46.197 | −46.197 |
  | −88.342 | −88.342 |
  | −6.498 | −6.497 |

- **The association statistics are not interaction tests.** MI and Gini β are large under
  main effects alone. In our null simulations below, with main effects present and
  M ≥ 2,000, 2N·MI rejected at 5 % in 3–100 % of replicates.

## B. Prototype kernel and speed

### What the prototype is

`validation/investigations/table_kernel/table_kernel.cpp` is a standalone program. It is
built by `build.sh`: g++ -O3 -march=native -fopenmp, linked against the engine's
`libhgsse_core.a` only so that it can call the engine's own `ContrastSolver`, `g2` and
bound functions for the 1-df scoring.

All counting modes use the same AVX-512 AND+popcount reduction over a word-major prefix
buffer, which is the engine's `PrefixKernel` pattern. Groups are contiguous word ranges, as
in the engine's stratified layout. Inputs are those of M14, written by `make_inputs.py`
with `head_to_head.py`'s loaders:

- GAMETES `Epistasis_2_Way_1000atts` (M = 1,600, c = 3);
- yeast BY×RM, CopperSulfate split at the median (M = 2,057, c = 2), thinned with `thin()`
  to 28,220 / 5,000 / 2,000 / 400 markers.

**Counting modes:**

- **`engine`**: replicates HGSSE's one-hot scan. Every channel tuple (c^k per position
  tuple; 1 for binary data) costs 2^(k−1) reductions (the AND monomials with the last
  column), followed by a Möbius step to 2^k cells.
- **`mono1`**: builds one full c^k table per position tuple. It counts "non-reference
  monomials" N(S, levels) (samples with site j at level v_j ≥ 1 for every j in S), caching
  single-site counts. That is (c−1)(c^(k−1) − 1) reductions per tuple. Level-0 cells follow
  by subtraction.
- **`mono2`**: as `mono1`, plus a precomputed pair cache. Only monomials with ≥ 3 sites are
  counted (and, at k = 2, the pair itself).

**Statistic modes:**

- **`none`**: table only.
- **`chan` / `chanb`**: derive every one-hot channel table from the shared table through
  its marginal array, then score it with the engine's `ContrastSolver`. `chan` skips
  nothing; `chanb` applies the engine's bound skipping at a fixed cut.
- **`chans`**: `chanb` with an extra closed-form screen in front (see C).
- **`omni`**: the omnibus contrast LR, fitted by IPF for every tuple.
- **`omnib`**: the same statistic with the closed-form screen, so IPF runs only when the
  bound reaches the cut.
- **`mi`**: 2N·MI.
- **`chanpb` / `omnip` / `omnipb`**: the one-group (no phenotype) versions.

**Cuts:** `chanb` and `chans` use the Bonferroni 1-df cut over c^k·C(L,k) channel tests.
`omnib` uses the Bonferroni χ²_{(c−1)^k} cut over C(L,k) tuples.

**Correctness checks:**

- On GAMETES subsets at k = 2, 3, 4, the maximum 1-df contrast G² over all channel tests
  is identical in all three counting modes.
- The C++ omnibus equals the Python reference (26.5916 vs 26.591584, all triples of 12
  SNPs). The plain omnibus also agrees (34.9727 vs 34.97269).
- On binary yeast, the omnibus G² equals the engine's 1-df contrast G²: the maximum is
  16.6109 in both.

### Popcount accounting

Each entry is the number of AND+popcount reductions per position tuple, one per group pass;
the groups together cover all M samples once.

| Data | k | Engine one-hot today: channel tuples × 2^(k−1) | Table `mono1` | Table `mono2` (pair cache) | MPI3SNP / Fiuncho (3^k per class) | PLINK (no missing) |
|---|---|---|---|---|---|---|
| c = 3 | 2 | 9 × 2 = 18 | 4 | 4 | 9 | 4 |
| c = 3 | 3 | 27 × 4 = 108 | 16 | 8 | 27 | – |
| c = 3 | 4 | 81 × 8 = 648 | 52 | 40 | 81 | – |
| c = 2 | 2 | 1 × 2 = 2 | 1 | 1 | 4 | – |
| c = 2 | 3 | 1 × 4 = 4 | 3 | 1 | 8 | – |
| c = 2 | 4 | 1 × 8 = 8 | 7 | 4 | 16 | – |

On c = 3 data the table needs **7–14× fewer reductions at k = 3 and 12–16× fewer at k = 4**.
Measured, counting alone is 14–20× faster: `engine` 2.1–2.4e6 vs `mono1` 2.9–3.4e7
tuples/s at k = 3.

On binary data there is no channel blow-up, and the table saves at most the lower-order
monomials. The pair cache (`mono2`) cut k = 3 from 4 to 1 reduction but did not run faster
(`engine` 5.5e7 vs `mono2` 5.1e7): at M ≈ 2,000 the reductions are short and per-tuple
bookkeeping dominates.

### Speed against M14

Main run: `speed.py`, 6 threads, load average 10–16 (shared machine). "HGSSE CPU now" was
re-measured in the same session on the same input (contrast, top_k = 100, wall including
Dataset build and annotation, as in M14). M14 columns are copied from
`validation/results/head_to_head.md`, which was measured at load 1–6.

| Data | k | Markers | Table counting only | Table + omnibus (screen + IPF) | Shared table + 1-df (`chanb`) | Engine-style counting + 1-df (`chanb`) | HGSSE CPU now | HGSSE CPU (M14) | HGSSE GPU (M14) | BitEpi 6 thr (M14) | PLINK fe / boost 6 thr (M14) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| GAMETES | 2 | 1000 | 5.2e7 | **3.2e7** | 4.3e6 | 4.3e6 | 2.8e6 (engine-only 4.7e6) | 4.6e6 | 8.7e6 | 8.8e5 (ran 1 thr) | 1.6e7 / 1.6e7 |
| GAMETES | 3 | 300 | 3.4e7 | **2.3e7** | 1.15e6 | 1.13e6 | 1.47e6 | – | – | – | – |
| GAMETES | 3 | 1000 | 3.4e7 | **2.2e7** | 1.20e6 | 1.20e6 | 1.59e6 | 1.93e6 | 9.1e7 | 8.7e6 | – |
| GAMETES | 4 | 100 | 1.2e7 | **2.8e6** | 2.8e5 | 3.5e5 | 4.5e5 | – | – | – | – |
| yeast | 2 | 28220 | 7.3e7 | **5.5e7** (same test as 1-df) | – | 3.0e7 | 2.9e7 | 3.7e7 | 5.8e8 | 2.3e6 | 4.5e7 / 3.6e7 |
| yeast | 3 | 2000 | 4.8e7 | **3.8e7** | – | 3.0e7 | 3.9e7 | 5.3e7 | 2.0e9 | 8.3e6 | – |
| yeast | 3 | 5000 | – | **4.2e7** (`mono2`) | – | – | – | 5.3e7 | 2.6e9 | 8.2e6 | – |
| yeast | 4 | 400 | 4.1e7 | **3.2e7** | – | 2.4e7 | 2.6e7 | 3.2e7 | 3.8e8 | 8.7e6 | – |

**Repeat at a different load** (`headline.py`; load 7–18, rising during the run):

| GAMETES | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| HGSSE CPU | 3.0e6 | 1.61e6 | 3.5e5 |
| Omnibus | 3.05e7 | 1.67e7 | 2.25e6 |
| `chanb` | 4.66e6 | 1.14e6 | 2.53e5 |
| `chans` | 9.8e6 | 1.72e6 | 3.27e5 |

**Phenotype-free (one group), GAMETES:**

| | k = 3 | k = 4 |
|---|---|---|
| Engine plain g2 | 3.6e6 | 9.5e5 |
| Omnibus with screen | 2.7e7 | 9.8e6 |
| Shared table + engine 1-df g2 with bounds | 2.3e6 | 4.3e5 |
| Engine-style counting + engine 1-df g2 with bounds | 2.0e6 | 4.6e5 |

The engine plain-g2 scan is itself as fast as the prototype's engine-style counting alone
(3.6e6 vs 3.7e6). The prototype's counting harness is therefore, if anything, slower than
the engine's, which makes the "counting is not the bottleneck" conclusion conservative.

### What the speed numbers say

1. **The gain comes from scoring one statistic per tuple instead of 27, not from
   counting.**
   - With the per-channel 1-df contrast scoring kept, shared-table counting ran at exactly
     the engine-style rate (GAMETES k = 3: 1.20e6 vs 1.20e6; k = 2: 4.3e6 vs 4.3e6). At
     k = 4 it was slower (2.8e5 vs 3.5e5).
   - The 27 per-channel bound/solver evaluations, plus deriving 27 channel tables, cost
     what the counting saved.
   - **So the option "keep the 1-df tests, change only how counts are obtained" is worth
     ~0 %.**
2. **A cheaper screen helps the existing 1-df path regardless of counting.**
   - The screen is the integer x·ln x decomposable bound: `chans`, the same test with the
     same hits.
   - It speeds up the per-channel path 1.3–2.1× on c = 3 (k = 2: 9.8e6 vs 4.7e6; k = 3:
     1.7–2.5e6 vs 1.1–1.35e6; k = 4: 3.3–4.0e5 vs 2.5–2.8e5).
   - It is the whole source of the 1.9× on binary yeast pairs.
   - This is a small, separable engine change that does not alter any test.
3. **The table + omnibus path at c = 3:**
   - k = 3: 10–15× the current CPU and about 2–2.5× BitEpi.
   - k = 2: about 2× PLINK.
   - It remains 4× below HGSSE's own GPU at k = 3.
   - At k = 4 IPF dominates: 0.5 % of tuples pass the screen and need about 280 IPF cycles
     each in a sparse 162-cell table. A Newton fit or a tighter screen would help there.
4. **GPU:** not prototyped. The GPU was in use by other jobs (45 % utilisation, so timings
   would not be reliable). The inference below is not measured: the same 27 → 1 reduction
   in per-tuple statistic work applies on the GPU. The table fits in registers or shared
   memory (54 counters at k = 3) and the screen is branch-light. IPF would run on the host
   for the few survivors.

## C. Statistics: what the table-level statistic should be

### Recommended statistic

The full (c−1)^k-df LR test of the k-way term given all (k−1)-way margins. With
`contrast=` it becomes the (k+1)-way site×group term given all k-way margins:
[X] (the sites' joint table) and [X_−j, Y] for each j.

- This is the direct multi-level generalisation of HGSSE's "pure k-way interaction": every
  lower-order term is a free nuisance parameter.
- For c = 2 it is identical to the current test.
- At k = 2 with case/control it is PLINK's BOOST model (verified above).

### Cost

There is no closed form.

- **IPF:** 4–8 cycles at k = 2, about 42 at k = 3 (GAMETES), 280–310 at k = 4 for sparse
  tables. A full IPF on every tuple runs at 5.9e5 (k = 3) and 2.2e4 (k = 4) tuples/s.
- **Screen:** [X][X_−j Y] is a decomposable sub-model of the null, so
  G²_omni ≤ min_j 2N·I(X_j ; Y | X_−j). This uses integer table lookups of n·ln n only,
  with early exit at the first j below the cut. In the phenotype-free case the bound is
  min over pairs (a,b) of 2N·I(X_a ; X_b | rest).
- **Effect of the screen:** at the Bonferroni cut only 1 / 2 / 4 tuples out of 5e5 / 4.5e6
  / 1.7e8 needed IPF at c = 3, k = 2 / 3, and 0.5 % at k = 4. On yeast it was 0.3 % at
  k = 2 and at most 0.013 % at k = 3–4. The bound is exact-arithmetic valid, so skipping never loses
  a tuple above the cut.
- **Top-K buffer:** a scan that ranks by G² with a top-K buffer can use the same screen
  against the running K-th score, as the engine does today.

### Alternatives considered

- **Wald or score test:** a score test needs the null fit anyway. A Wald test needs the
  saturated log-cell contrasts, which are undefined with empty cells unless one adds
  constants (as Ueki–Cordell add 4.5). We do not recommend either.
- **Max over the 1-df channel contrasts with a per-tuple correction:** this is what the
  engine does today. Bonferroni over 27 channels × tuples is the same family as the current
  `n_evaluated` count.

### Exact p-value

None at scan scale.

- Conditional on the sufficient margins, the fibre of tables is (c−1)^k-dimensional, not
  the one-dimensional `c − u·s` line the engine enumerates. An exact test needs fibre
  enumeration or Markov-basis MCMC.
- Neither can certify p ~ 10⁻¹⁰ at Bonferroni level. A Monte-Carlo or bootstrap p can only
  rank retained hits; `hits.verify` already has a parametric-bootstrap omnibus.
- Significance therefore rests on χ²_df asymptotics, and calibration matters (D).

### Tarone

- **Full Tarone does not carry over.** An asymptotic test has no minimum attainable p, and
  computing an exact p_min would need the multi-dimensional fibre. On rare variants, full
  Tarone was the 1-df path's largest power gain (M12: 0.00 → 0.88 at k = 4 rare). The
  omnibus forfeits that.
- **Minimal Tarone does carry over.** A tuple whose fibre is a single point has G² = 0 with
  certainty and can be dropped from the count. Two practical forms:
  - a sufficient count: some 2^k sub-box of level pairs admits a move;
  - the cheap necessary form: G² > 0.

  Both depend only on the conditioning margins.

### Strata (`strata=`, common effect)

Same IPF machinery, with no new mathematics. The test compares two log-linear fits on the
S × c^k table:

| Model | Fitted margins |
|---|---|
| Null | [H, X_−j] for each j |
| Alternative | [H, X_−j] for each j, plus the pooled [X] |

df = (c−1)^k. Cost is about 2 IPF fits × S. The decomposable screen also generalises
(conditional MI given H). There is no exact stratified p (the engine has one for 1 df).

### Contrast (`contrast=`)

The omnibus contrast is the c^k × 2 table's (k+1)-way term: "does the k-way term differ
between groups". With case/control labels this is the interaction counterpart of the
competitors' association statistics. MI and Gini do not adjust for main effects; the
omnibus does.

With strata, groups × strata cells are handled by the same fit with one extra dimension.

### Sparse cells

A 27×2 table at M ≈ 2,000 has many empty cells (the expected recessive-cell count is
M·MAF⁶/2).

- With nominal df the test is strongly **conservative** when an allele is rare. Mean G² was
  1.3–4.7 against 8 at MAF 0.05–0.1.
- It is slightly **liberal in the tail** at M = 2,000 with common alleles: rejection 0.002
  at 10⁻³ (2×) and 0.00035 at 10⁻⁴ (3.5×), from 20,000 null replicates.
- At M = 20,000 it is calibrated: mean 8.15, 0.0014 at 10⁻³.
- At k = 4 on c = 3 with M ≈ 1,600 the table (81×2) is too sparse to test. On the GAMETES
  heterogeneity set the significant M14 4-tuple (16,17,18,19) has one-hot exact Bonferroni
  log10 p = −8.0, but omnibus G² = 0.05 on 16 nominal df.
- Options:
  - a df adjustment, as BOOST subtracts empty margins;
  - per-tuple effective df (rank of the fitted design);
  - calibrating the tail on permutations.

  None was prototyped.

### The one-hot tests do not test "no k-way term" on multi-level sites

This is a finding that bears on existing results.

**Setting:** case/control data whose logit has only main effects and pairwise
site×site epistasis (dominant-by-recessive and additive products). There is no 3-way term,
so the 4-way site×site×site×phenotype term is exactly zero.

**Result:** the one-hot 3-site channel contrasts reject far above nominal, and increasingly
so with M. Merging levels ("this genotype vs the rest") is not collapsible: it turns a
multi-level pairwise interaction into spurious channel 3-way terms. The omnibus stays at or
below nominal.

| Scenario (k = 3) | M | MAF | One-hot exact, p < 10⁻³ | One-hot asymptotic, p < 10⁻³ | Omnibus, p < 10⁻³ |
|---|---|---|---|---|---|
| moderate pairwise | 2,000 | 0.3 | 0.00056 | 0.00115 | 0.00088 |
| moderate pairwise | 20,000 | 0.3 | 0.00122 | 0.00163 | 0.00100 |
| moderate pairwise | 20,000 | 0.05/0.3/0.3 | 0.00211 | 0.00339 | 0.00025 |
| moderate pairwise | 100,000 | 0.3 | **0.00674** | 0.00741 | 0.00075 |
| moderate pairwise | 100,000 | 0.05/0.3/0.3 | **0.01361** | 0.01467 | 0.00000 |
| strong pairwise | 20,000 | 0.3 | **0.02096** | 0.02415 | 0.00060 |
| main effects only | 20,000 | 0.3 | 0.00089 | 0.00111 | 0.00140 |

In the "strong" scenario one pairwise cell is near separation (raw log-OR ≈ 5.6). The
omnibus is conservative there: mean G² 6.6 against df 8, confirmed equal to an independent
logistic-deviance fit.

**What this means:** the inflation grows without bound in M, because the spurious term is
real in the collapsed table. Around strong pairwise epistasis between multi-level sites, a
one-hot k = 3 scan will eventually report false triples that contain the pair.

**What it touches:** results that use one-hot channels on multi-level sites at k ≥ 3:

- GAMETES rows of M14;
- SELEX one-hot nucleotide scans (c = 4);
- any `reduction="onehot"` result at k ≥ 3.

Binary data (yeast, `major_minor` reductions) is not affected.

Not measured here: the size of this effect on those specific datasets.

## D. Power by simulation

### Design

Script: `sims.py`. Settings:

- **Genotypes:** 0/1/2 in Hardy–Weinberg proportions, independent sites.
- **Phenotype model:** logit P(case) = b0 + Σ main_j·(g_j − 2p_j) + β·f(g). The main
  effects are always present, as nuisance terms. f is standardised to unit variance, and
  b0 gives prevalence ≈ 0.5.
- **Family:** all triples of 1,000 SNPs (1.66e8) for k = 3; all pairs of 10,000 SNPs
  (5.0e7) for k = 2.
- **Methods:**
  - *one-hot*: the real engine (`hgsse.scan(contrast=y)`, one-hot, min_maf 0.01 as in M14)
    on the k SNPs; minimum exact p over the channel tests; Bonferroni over c^k × family.
  - *omnibus*: χ²_{(c−1)^k} p; Bonferroni over the family.
  - *assoc*: 2N·MI as χ²_{c^k−1}; Bonferroni over the family.
- **Effect grid:** each effect size is centred on the omnibus 50 %-power point from a
  noncentral-χ² pilot.
- **Replicates:** 200 per point at k = 3, 100 at k = 2.

### β at 50 % power

Smaller β means more power. The ratio is one-hot over omnibus; ratio² is the equivalent
sample-size ratio.

| k | M | Shape | MAF | β50 one-hot (engine, exact) | β50 omnibus | Ratio | Ratio² |
|---|---|---|---|---|---|---|---|
| 3 | 2000 | additive×additive×additive | 0.3 | 0.432 | 0.349 | 1.24 | 1.53 |
| 3 | 2000 | additive (one rare site) | 0.05/0.3/0.3 | 0.454 | 0.453 | 1.00 | 1.01 |
| 3 | 2000 | single cell (1,1,1) | 0.3 | 0.830 | 0.897 | 0.92 | 0.86 |
| 3 | 2000 | parity (XOR of heterozygotes) | 0.3 | 0.319 | 0.334 | 0.95 | 0.91 |
| 3 | 2000 | dom XOR rec XOR dom | 0.3 | 0.554 | 0.575 | 0.96 | 0.93 |
| 3 | 20000 | additive×additive×additive | 0.3 | 0.126 | 0.108 | 1.17 | 1.36 |
| 3 | 20000 | additive (one rare site) | 0.05/0.3/0.3 | 0.122 | 0.111 | 1.10 | 1.21 |
| 3 | 20000 | single cell (1,1,1) | 0.3 | 0.214 | 0.234 | 0.92 | 0.84 |
| 3 | 20000 | single cell (1,1,1), rare | 0.05/0.3/0.3 | 0.187 | 0.203 | 0.92 | 0.85 |
| 3 | 20000 | single cell (2,2,2) | 0.4 | 0.183 | 0.204 | 0.90 | 0.81 |
| 3 | 20000 | dom × dom × rec | 0.3 | 0.218 | 0.228 | 0.96 | 0.91 |
| 3 | 20000 | dom XOR rec XOR dom | 0.3 | 0.169 | 0.180 | 0.94 | 0.88 |
| 3 | 20000 | parity | 0.3 | 0.0992 | 0.106 | 0.93 | 0.87 |
| 2 | 2000 | additive × additive | 0.3 | 0.360 | 0.305 | 1.18 | 1.39 |
| 2 | 2000 | additive (one rare site) | 0.05/0.3 | 0.355 | 0.335 | 1.06 | 1.12 |
| 2 | 2000 | single cell (1,1) | 0.3 | 0.467 | 0.482 | 0.97 | 0.94 |
| 2 | 2000 | single cell (2,2) | 0.4 | 0.574 | 0.544 | 1.05 | 1.11 |
| 2 | 2000 | dom × rec | 0.3 | 0.537 | 0.550 | 0.98 | 0.95 |
| 2 | 20000 | additive × additive | 0.3 | 0.111 | 0.094 | 1.18 | 1.40 |
| 2 | 20000 | single cell (1,1) | 0.3 | 0.145 | 0.152 | 0.95 | 0.90 |
| 2 | 20000 | single cell (2,2) | 0.4 | 0.112 | 0.118 | 0.95 | 0.90 |
| 2 | 20000 | dom × rec | 0.3 | 0.139 | 0.146 | 0.95 | 0.90 |

**No method had power** at M = 2,000, k = 3, for these shapes:

- single cell (2,2,2) at MAF 0.4;
- single cell (1,1,1) with one site at MAF 0.05;
- dom×dom×rec.

All of one-hot exact, one-hot asymptotic and omnibus stayed at 0.00–0.13 up to a raw
log-OR of 4 (`results/power_extra.jsonl`). The expected cell counts are about 8–50
samples, against a 1.66e8-tuple family.

### Reading the power results

- **Omnibus wins on spread effects:** additive products, 1.1–1.5× sample size.
- **One-hot wins on effects aligned with one channel combination:** single genotype cells,
  heterozygote parity, dominant/recessive indicators, 1.1–1.2× sample size.
- **The differences are modest either way.** Neither method dominates.
- **assoc (MI)** has the highest "power" in most cells only because it also detects the
  main effects that are always present. Under main effects alone its null rejection rate
  at 5 % was 0.03–1.00 for M ≥ 2,000. It is not a test of interaction.
- **Real data, GAMETES:**
  - 3-way planted set: omnibus Bonferroni (1,140 tuples) log10 p = −85.4 vs one-hot
    −87.2 (26,324 tests); both rank it 1st and both report exactly one significant tuple.
  - Pairs: equal to M14's PLINK BOOST column. That column tracks HGSSE contrast to within
    0.7 decades, except one dataset where BOOST is 4 decades stronger (−88.3 vs −84.3).

### Null calibration

Full table: `summarize.py null`.

| Test | k | M | MAF | Mean G² (df 8) | Rate at 0.05 | Rate at 10⁻³ |
|---|---|---|---|---|---|---|
| Omnibus, main effects | 3 | 2000 | 0.3 | 8.70 | 0.072 | 0.0020 |
| Omnibus, main effects | 3 | 20000 | 0.3 | 8.15 | 0.051 | 0.0014 |
| Omnibus, main effects | 3 | 2000 | 0.05 or 0.1 | 4.67 / 2.85 | 0.008 / 0.002 | 0 |
| Omnibus, main effects | 3 | 500 | 0.3 | 7.98 | 0.060 | 0.0010 |

At k = 2 (df 4) the omnibus is close to nominal: mean 3.7–4.2, rate at 5 % 0.036–0.060.

The engine's one-hot exact p is conservative under main effects (0.010–0.048 at 5 %). It is
anti-conservative only under pairwise epistasis, as shown in the table in C.

## E. Build cost in engine terms

**Proposed API:** `scan(..., statistic="omnibus")`. The default stays `"channel"`, today's
1-df tests. The statistic needs a multi-level reduction: `onehot` datasets already store
the level planes as their channel columns, so no new ingestion is needed.

Further design decisions:

- **Reference level:** take the most frequent level as reference, so that the counted
  planes are sparse.
- **`min_maf` filtering:** the table must still count filtered rare levels, or merge them
  explicitly.

### Files that change

| Area | Change | Agent-days |
|---|---|---|
| `src/core` counting | New `TableKernel<K>`: the `mono1` monomial buffer and level-0 subtraction (~300 lines, adapted from the prototype); complete-case masks for missing data | 2 |
| `src/core` statistics | IPF fit (plain, contrast, strata, contrast + strata), integer x·ln x decomposable screen, χ²_df p in log space, df handling for empty margins | 3 |
| `scan_cpu.cpp` | New scanner path per K (plain, strata, complete-case variants); a candidate becomes the position tuple, not the channel tuple | 2 |
| Top-K / histogram / rescoring | Rank by −log10 p if df varies per tuple, not by G²; `Hits.table` becomes c^k (×groups) cells and `cols` becomes per-locus; `rescore_rank` and annotation need a table path; the exact-p columns become NaN; minimal-Tarone count by the new identifiability rule; full Tarone raises | 2 |
| Python API | `statistic=` plumbing, validation of incompatible options (`tarone="full"`, `local_null` twins rules), `Hits` columns, docs (`API.md`, `STATISTICS.md`) | 2 |
| Allocator / tuner | Candidate counts per position tuple (C(L,k), not c^k·C(L,k)); Bonferroni z_N becomes a χ²_df threshold; testable-fraction pre-flight needs the new rule; cost model for the new kernel | 2 |
| CUDA (second phase) | New fixed-topology kernel: per-thread c^k×G counters in registers or shared memory, in-kernel screen, host IPF for survivors; strata variant | 4–6 |
| Tests | Reference checks against `omnibus.py`, PLINK BOOST equality at k = 2, c = 2 equality with the 1-df contrast, null calibration | 2 |

**Total: about 15 agent-days for CPU** (plain, contrast and strata). CUDA adds about 5.

**Separately (about 1–2 agent-days, recommended regardless):** add the integer x·ln x
decomposable screen as a first-stage skip in the existing 1-df contrast and plain paths.
The tests and hits are unchanged. Measured gain: 1.3–2.1× on c = 3 and up to 1.9× on binary
pairs.

### Validations to re-run or extend

- **`head_to_head.py` (M14):** add omnibus columns and timings; GAMETES k = 2–4; yeast is
  unchanged because c = 2.
- **`epistasis.py`, `higher_order_controls.py`, `audit_stats.py`:** calibration and power
  rows for the new statistic, including the one-hot non-collapsibility null from C.
- **`selex.py`, `selex_contrast.py`, `selex_replicates.py`:** one-hot nucleotides (c = 4,
  4^k cells; the table is feasible at k ≤ 3–4).
- **`strata_m11.py`, `contrast_m15.py`:** strata and contrast variants of the omnibus.
- **`tarone.py`:** minimal-Tarone count only; document that full Tarone is unavailable.
- **`allocator.py`, `allocator_cost.py`:** new cost model and family counts.
- **Datasets with c ≥ 5 (amino acids, c = 20): not candidates.** The 20^k table is
  infeasible beyond k = 2. Those keep the channel tests.

## What is measured and what is inferred

**Measured:**

- all speed rows (load recorded per row; the machine was shared, load 7–18);
- popcount counts (static, from the code);
- prototype/engine equality checks;
- BOOST equality;
- power tables and null rates (deterministic seeds; 100–200 replicates per power point,
  2,000–20,000 per null cell, engine one-hot on 1,000 replicates per null cell);
- the GAMETES 3-way and heterogeneity k = 4 comparisons.

**Inferred, not measured:**

- the GPU benefit;
- the omnibus calibration at Bonferroni tail levels (10⁻¹⁰): only 10⁻⁴ was reachable by
  simulation;
- behaviour with LD between sites (all simulations used independent sites);
- the size of the one-hot non-collapsibility effect on existing real-data results;
- the agent-day estimates;
- strata/omnibus details: no strata prototype was run.

## Files

| File | Purpose |
|---|---|
| `table_kernel.cpp`, `build.sh` | standalone C++ prototype (links `build/libhgsse_core.a`) |
| `make_inputs.py` | writes the M14 inputs to `validation/cache/table_kernel/` |
| `speed.py`, `headline.py`, `engine_profile.py` | timings (engine and prototype) |
| `omnibus.py` | numpy/scipy reference: omnibus contrast / plain LR (IPF), 2N·MI, decomposable bound |
| `sims.py` | power and null calibration (real engine for the one-hot tests) |
| `summarize.py` | renders `results/*.jsonl` as the tables above |
