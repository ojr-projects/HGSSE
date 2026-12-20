# Investigation: a permutation (Westfall–Young) family-wise threshold

Status: investigation only. The engine was not changed. Prototype scripts are in
`validation/investigations/westfall_young/` and their raw outputs (per-permutation minima,
timings) are in its `results/` folder.

## Question and short answer

HGSSE corrects a scan by Bonferroni over the candidates that can reject: `n_testable`
by default, or the full-Tarone count `n_testable_tarone` (M12, `tarone="full"`, CPU,
plain g2 only). Bonferroni treats the tests as if they were independent. They are not.
Overlapping tuples share sites, linked markers are near-copies of each other, and the 4
one-hot channels of a DNA site are dependent. The Westfall–Young (WY) min-P procedure
measures the joint null law of the family minimum p by permutation, so it would replace
the over-count with an effective one.

**Recommendation: build it for `contrast=` scans only (two or more groups, with or without
`strata=`), not for plain g2 or strata-only scans.** How much the threshold loosens depends
almost entirely on how dense the linkage is:

| data (contrast = label permutation) | WY threshold / Bonferroni threshold (exact p) |
|---|---|
| yeast BY×RM, k = 2, 5,000 / 7,055 / 10,000 / 28,220 markers | 18–21× / 20–60× (median 38) / 44× / 221× |
| yeast BY×RM, k = 3, 300 / 1,000 / 2,000 markers | 1.8–2.1× / 5.3× / 13× |
| HT-SELEX bound vs background, one-hot DNA, k = 2 / k = 3 (6 libraries) | 0.9–1.1× / 1.3–1.5× |
| 1000 Genomes EUR, no phenotype | no valid permutation exists (see below); a model-based bootstrap suggests 4.9× vs Bonferroni, 1.4× vs full Tarone at k = 3 |

On the M14 yeast detection scan (19 binarised traits, 7,055 markers, k = 2), the
per-trait WY threshold finds 5 of the 266 published QTL–QTL pairs. Bonferroni finds 1.
Significant 50-kb clumps go from 1 to 6, and significant pairs from 3 to 288.

On the GPU a permutation is cheap: one contrast re-scan takes 0.14 s for all 398 M
marker pairs of the yeast cross, so 1,000 permutations take 2.3 minutes. A first version
can therefore be a driver that re-scans once per permutation. An in-kernel version mainly
saves per-call overhead.

For plain g2 (no phenotype) nothing is exchangeable under the k-way null. Permuting rows
per site tests a different null and comes out stricter than the full-Tarone count we
already have (0.24× on 1000 Genomes, k = 3). A parametric bootstrap is valid only for
chain-structured data, which real haplotypes are not. Full Tarone should stay the
correction there.

## A. What competitors do (source read from `hgsse_pub_data/tool_*`)

The tarballs were unpacked into `validation/cache/wy_tools/`. Nothing in them was built
or run.

**FastCMH / FastWY-light**
(`FastCMH/.../C/single_analysis/wy/significant_interval_search_wy_exact.c`, and `_wy_chi.c`
for the χ² version). This is the Westfall–Young-light algorithm of Llinares-López et al.
on genomic intervals, with Fisher's exact test.

- **What is permuted.** The binary class labels. `siswy_init` draws J permutations up front
  (`randperm`, a Fisher–Yates shuffle of `Y_tr`). They are stored transposed,
  `Y_tr_perm[observation][permutation]`, so the J permuted labels of one observation are
  contiguous.
- **Batched permutations per pattern.** For each pattern, one pass over the observations
  that carry it adds that observation's J permuted labels into `a_cnt[0..J)`. That gives
  the J permuted cell counts at once, then J p-values from one precomputed hypergeometric
  table (`precompute_pvals(x)`, which depends only on the pattern support x). See
  `process_first_layer_threshold` and `process_intervals_threshold`.
- **Tarone minimum attainable p.** `psi[x]` is Fisher's minimum attainable p for support x
  (`psi_init`). It depends only on x, n and N, which do not change under permutation. A
  pattern is processed only if `psi[x] <= delta` (`ISTESTABLE`). Children of patterns with
  too large a support are pruned (`ISPRUNABLE`) because ψ is monotone along the interval
  lattice.
- **The "light" decreasing threshold.** All J permutations are scanned in a single pass.
  `min_pval[j]` holds the running family minimum of permutation j. `FWER` is the fraction
  of permutations whose running minimum is at most δ. It is updated incrementally: a
  permutation is counted once, when its minimum first drops below δ. Whenever
  `FWER > alpha`, `decrease_threshold()` moves δ down to the next ψ level ("shrinking the
  W") and recounts. Because δ only decreases, a pattern skipped at an earlier δ would
  also be skipped now. Its p-values in the permuted data are all at least ψ > δ, so they
  can only change minima that lie above the final threshold.
- **Final threshold.** `compute_corrected_significance_threshold` sorts `min_pval` and
  takes the ⌊αJ⌋-th smallest value. If the next value ties with it, the procedure steps
  down past the tie, so that at most ⌊αJ⌋ permutation minima are at or below the threshold.
- **Strata.** There are none in the WY code. The stratified CMH search
  (`C/meta_analysis/non_wy/significant_interval_search_meta_cmh.c`) has only a Tarone
  version, with no permutation variant.

**LAMP FastWY** (`lamp/lamp-master/fastwy.py`; C++ port
`lamplink/lamplink-master/FastWYCore.cpp`, called from `lamp.cpp` as `--fastwy`, default
`fastwy_nperm = 1000`).

- **What is permuted.** The transaction labels. `permuteData` shuffles the value list:
  `random.shuffle`, or `std::shuffle` with `mt19937` in C++.
- **How each permutation is processed.** Each permutation runs separately
  (`calculateMinimumPValue`). Starting at the largest support, it lowers the minimum
  support σ one step at a time and tests the frequent itemsets with support ≥ σ (LCM
  closed itemsets). It stops as soon as the permutation's current minimum p is below
  `bound(σ)`, the minimum attainable p of any itemset with support below σ. From that
  point no rarer pattern can lower the minimum.
- **How the threshold is formed.** `adjustedThreshold` takes the ⌊αJ⌋-th smallest minimum
  with the same tie rule. Adjusted p-values (`adjustPval`) are the fraction of permutation
  minima at or below each observed p.
- **Strata.** There is no stratification. LAMPLINK sets up PLINK's cluster permutation
  structure (`perm.setPermClusters`) for PLINK's own single-SNP permutation tests. The
  FastWY path shuffles every transaction freely.

**CAsMap** (`CAsMap/CAsMap-master/libsigpatsearch/`). The released library has Tarone
searches only: `SignificantIntervalSearchFais`, `...FastCmh` and `SignificantItemsetSearchFacs`.
WY survives only as dead code: a `SummaryWy` class whose permutation output is commented
out in `Summary.cpp`, and comments in `SignificantFeaturesSearch.h:131-135` that mention a
removed `SignificantIntervalSearchWy#randperm`. Its CMH (covariate) searches use Tarone,
not permutation.

**Summary of the field.** WY with a Tarone-style ψ skip is implemented only for unstratified
binary labels, where the per-pattern ψ does not change under label permutation. Nobody in
this set permutes within strata.

## B. Design for HGSSE: what is exchangeable in each mode

The WY threshold controls the FWER strongly when, for the true null hypotheses, the joint
law of their p-values under the data-generating process equals (or is dominated by) their
joint law under the permutation distribution. This condition is called subset pivotality.
Weak control (under the global null only) needs exchangeability under that global null.

| mode | permutation | exchangeable under | verdict |
|---|---|---|---|
| `contrast=` two groups, no strata | shuffle the group labels over all rows | "labels independent of every genotype" (the global null) | **valid**; partial nulls checked by simulation (below) |
| `contrast=` with `strata=` | shuffle labels **within** each stratum | "labels independent of genotypes given the stratum" | **valid** (the exchangeable unit is the stratum; this is CMH-style restricted permutation) |
| `contrast=` with > 2 groups | shuffle labels (within strata) | as above | valid; same driver |
| `strata=` without contrast | nothing: the stratum is a nuisance label, not a tested one; permuting it destroys the adjustment and tests nothing | – | **no valid permutation** |
| plain g2, no phenotype | per-site row permutation, one-site permutation, parametric bootstrap, effective-number estimate | see below | **no valid permutation**; only model-based effective-number estimates |

**Why the contrast exact p and label permutation fit together (derivation, two groups, no
strata).** Condition on the pooled table c and on group 1's (k−1)-way margins. Group 0's
margins are then the pooled margins minus group 1's. Under random relabelling with fixed
group sizes, group 1's table is multivariate hypergeometric, `P(c¹) ∝ Π_x C(c_x, c¹_x)`.
Fixing the margins leaves only `c¹ = c¹_obs − u·s`, so
`P(u) ∝ Π_x 1/[(c¹_x − u s_x)! (c⁰_x + u s_x)!]`.

These are exactly the Zelen-type weights of the engine's two-group exact contrast p
(STATISTICS.md, "Exact p (two groups, no strata)"). Each exact contrast p is therefore
also an exact permutation p conditional on the margins. A WY threshold built on those
p-values cannot be stricter than Bonferroni beyond Monte Carlo error. The measurements
agree: every exact-p ratio is ≥ 1 within its interval, except one J = 1,000 SELEX run
(ALX3, k = 2), whose J = 10,000 repeat gives 1.12 [1.02, 1.22].

**Partial nulls.** Here the groups differ in margins and pairwise LD but not in the k-way
term. Label permutation produces groups that do not differ at all, so subset pivotality is
not guaranteed. Two simulated designs test exactly this case: `C-part-k2`, where the groups
have different allele frequencies, and `C-part-k3`, where each group is its own Markov chain
with different frequencies and LD. Both held the FWER (table in C.4).

**Plain g2 (no phenotype), analysed honestly.**

- **Per-site independent row permutation.** This makes all sites mutually independent.
  For k = 2 that is the global null (every pair independent), so the procedure has weak
  control. But in any LD data the global null is false, and subset pivotality fails: the
  true-null pairs of a linked region have correlated statistics, while their permuted
  copies do not.
  For k ≥ 3 the permutation also destroys the (k−1)-way margins that the test conditions
  on. The permuted family is a different family: on 1000 Genomes, k = 3, the replicates
  have 346,820 Tarone-testable triples where the real data have 35,968.
  Measured: in simulated null chains (`P-site-k3`) it held FWER at 0.026–0.028, but only
  because its threshold is about Bonferroni (0.91× with the asymptotic p). On 1000 Genomes
  it is 0.81× Bonferroni and **0.24× the full-Tarone threshold**, stricter than what we
  have. Not useful.
- **Permuting one site of each tuple.** This has the same defect (it breaks every margin
  involving that site), and there is no family-level version, because every site belongs
  to many tuples.
- **Parametric bootstrap from a fitted null model.** This is valid if the model lies inside
  the null for every tested tuple. For k ≥ 3 that is a strong restriction. Summing out a
  site linked to several tuple members creates a k-way term in their marginal table (the
  hidden-node effect). So the simple models whose every k-subset lacks a k-way term are
  chain-like: a first-order Markov chain along one site order, whose every subset is again
  a chain (as `hgsse.synth.binary_ld` notes).
  - When the data really are such a chain (`P-boot-k3`), the bootstrap holds FWER (0.044
    exact, 0.052 asymptotic) and loosens the threshold 2.2× vs Bonferroni and 2.1× vs full
    Tarone.
  - Real haplotypes are not a first-order chain. Their replicates have 206,363
    Tarone-testable triples against 35,968 in the data, and the real data carry many genuine
    k = 3 haplotype terms (human_strata.md: ≥ 20,000 Bonferroni hits). The 1000 Genomes
    number (4.9× vs Bonferroni, 1.44× vs full Tarone, M_eff / n_testable = 0.20) is
    therefore an effective-number estimate under a misspecified model, not an FWER
    statement.
  - For k = 2 the bootstrap is simply invalid: a chain has pairwise LD, so every linked pair
    is non-null and the measured ratio is 0.
- **Effective-number-of-tests corrections** (Li–Ji, eigenvalues). These are built on the
  correlation of the genotypes, not on the correlation of k-way statistics of overlapping
  tuples, which is a different and much weaker object. For example, the 1-df statistics of
  two pairs sharing one site are asymptotically uncorrelated under independence. Such a
  correction carries no guarantee.

Conclusion for plain g2: no scheme gives a valid FWER statement beyond what Tarone already
gives. Keep `tarone="full"`.

**Combination with the M12 Tarone bound and with top-K retention.**

- WY subsumes Tarone. Untestable or coarse tests rarely produce a small permutation
  minimum, so they automatically weigh less. The exact-p ratios (1.4–3.4× in simulation,
  above the asymptotic ones) are largely this discreteness effect. Tarone alone captured
  only 1.03× of it in the same simulations.
- **What the kernel must return per permutation.** The family minimum p over all
  candidates, not the retained hits of the observed scan. The observed top-K buffer is
  irrelevant to the permutations. Each permutation needs only its own running maximum
  statistic (a J-vector).
- **Exact-p minP.** The exact p is not monotone in G², so each permutation also needs a
  small buffer of its top K′ candidates by G² for exact rescoring (J × K′).
  - The prototype uses K′ = 30. The minimiser of the exact p was never deeper than rank 8
    (synthetic), 6 (yeast) or 3 (SELEX). The approximation is therefore unlikely to bite,
    but it is not certified.
  - Certifying it needs the FastWY argument: no candidate outside the buffer can beat the
    buffer's best exact p if its minimum attainable p exceeds that value. That needs a
    p_min for the contrast test. M12 does not have one, and under permutation it changes
    (the group tables change).
  - A permutation-invariant bound would come from the pooled table, which does not change
    under permutation (an open item).
  - The cheaper alternative is maxT on the 1-df statistic (asymptotic p). It is valid
    whatever the sparsity, because the permutation calibrates the statistic. It needs no
    exact p, but it gains less (the "asymptotic" columns below) because sparse tables
    dominate the maximum.
- **The FastWY "light" trick in HGSSE.** HGSSE already has the analogue for the asymptotic
  statistic. The CPU contrast scan skips the full solve of any candidate whose cheap upper
  bound (`g2_contrast ≤ Σ per-cell bounds`, `scan_cpu.cpp`) cannot enter the top-K. With
  K = 1 or 30 per permutation this skipped 96.5–99.99 % of yeast candidates (timing table).

## C. Prototype and measurements

The prototype runs one public `hgsse.scan` per permutation. Exact p is computed for the top
30 hits of each permutation. Thresholds use the FastWY rule. Each 95 % Monte Carlo
interval comes from binomial order statistics of the permutation minima (a
distribution-free interval for the 5 % quantile). Seeds are fixed in each script.

- **Ratio.** "WY / Bonferroni" is t_WY / (α / n), where n is `n_evaluated` for the
  asymptotic p and `n_testable` for the exact p. A ratio of 20 means the per-test
  threshold is 20 times larger.
- **z columns.** These are the two-sided normal equivalents of the two thresholds.

### C.1 Yeast BY×RM, binarised trait as `contrast=`

Genotypes and traits come from `validation/head_to_head.py` (`load_yeast`, `binarise`: high
means above the median). Markers are evenly thinned, MAF ≥ 0.05, and every SNP tuple is
tested. M = 1,812–2,085 segregants.

| data | k | tests (n_testable) | J | WY / Bonf, asymptotic [95 % MC] | WY / Bonf, exact [95 % MC] | Bonf z | WY z (exact) | device | s / perm |
|---|---|---|---|---|---|---|---|---|---|
| CopperSulfate, 5,000 markers | 2 | 12,497,500 | 1000 | 12.1 [10.3, 18.7] | 17.6 [16.5, 27.8] | 5.88 | 5.39 | CPU 6 thr | 0.391 |
| Lactate, 5,000 markers | 2 | 12,497,500 | 1000 | 15.7 [11.1, 22.3] | 21.1 [19.4, 33.8] | 5.88 | 5.36 | CPU 6 thr | 0.376 |
| Diamide, 5,000 markers | 2 | 12,497,500 | 1000 | 14.3 [10.2, 18.7] | 20.0 [12.7, 31.4] | 5.88 | 5.37 | CPU 6 thr | 0.409 |
| CopperSulfate, 10,000 markers | 2 | 49,995,000 | 1000 | 31.5 [24.8, 48.7] | 43.6 [28.2, 70.9] | 6.11 | 5.48 | GPU | 0.038 |
| CopperSulfate, all 28,220 markers | 2 | 398,170,090 | 1000 | 187 [128, 237] | 221 [205, 349] | 6.43 | 5.56 | GPU | 0.167 |
| CopperSulfate, 300 markers | 3 | 4,455,091 | 1000 | 1.19 [0.95, 1.71] | 2.06 [1.47, 3.33] | 5.71 | 5.59 | CPU 6 thr | 0.101 |
| Lactate, 300 markers | 3 | 4,455,086 | 1000 | 1.10 [0.73, 1.50] | 1.77 [1.37, 3.50] | 5.71 | 5.61 | CPU 6 thr | 0.115 |
| Diamide, 300 markers | 3 | 4,455,091 | 1000 | 1.43 [1.15, 1.78] | 2.07 [1.72, 3.72] | 5.71 | 5.59 | CPU 6 thr | 0.106 |
| CopperSulfate, 1,000 markers | 3 | 166,156,413 | 1000 | 2.63 [1.68, 3.02] | 5.34 [4.92, 5.76] | 6.30 | 6.03 | GPU | 0.105 |
| CopperSulfate, 2,000 markers | 3 | 1,330,941,735 | 300 | 5.17 [3.31, 7.44] | 13.3 [5.7, 15.4] | 6.61 | 6.22 | GPU | 0.679 |

The median |r| between adjacent markers is 0.99 at 5,000 markers and 0.77 at 300. The
ratio grows with marker density: n grows as markers² (or markers³), while the effective
number of independent loci in a cross of about 2,000 segregants saturates.

**What it is worth: the M14 detection scan.** This is the `head_to_head.py` setting: 19
traits, every 4th marker (7,055), k = 2, exact p, a per-trait WY threshold from J = 200 GPU
permutations, and the top 5,000 observed hits checked. Published pairs are matched as in
M14 (±50 kb at both ends); clumps are greedy 50-kb clumps.

| trait | WY / Bonf [95 % MC] | pairs Bonf / WY | clumps Bonf / WY | published found Bonf / WY (of n) |
|---|---|---|---|---|
| Ethanol | 19.7 [7.0, 56.8] | 3 / 110 | 1 / 2 | 1 / 1 (8) |
| Formamide | 52.3 [20.3, 86.3] | 0 / 81 | 0 / 2 | 0 / 2 (15) |
| Raffinose | 35.2 [8.9, 65.6] | 0 / 81 | 0 / 1 | 0 / 1 (15) |
| Xylose | 37.6 [21.5, 90.3] | 0 / 16 | 0 / 1 | 0 / 1 (12) |
| 15 other traits | 19.9–60.0 (median 39.8) | 0 / 0 | 0 / 0 | 0 / 0 |
| **total, 19 traits** | median 38.2 | **3 / 288** | **1 / 6** | **1 / 5 (of 266)** |

At Bonferroni this reproduces M14 (1 published pair significant). The full per-trait table
is in `results/yeast_worth.json`.

### C.2 HT-SELEX, bound (fg) versus background (bg), one-hot DNA

Libraries are loaded with `validation/selex_replicates.py`; deduplicated raw reads, missing
`"major"`, `contrast=` with reference `bg`, and every window tuple is tested.

| library (read length, fg / bg reads) | k | tests | J | WY / Bonf, asymptotic | WY / Bonf, exact | s / perm (CPU) |
|---|---|---|---|---|---|---|
| ELK1 (20 nt, 19,823 / 99,668) | 2 | 3,040 | 1000 | 1.06 [0.74, 1.35] | 1.10 [0.77, 1.42] | 0.031 |
| ELK1, repeat (other seed) | 2 | 3,040 | 10000 | 1.05 [0.93, 1.15] | 1.09 [0.96, 1.21] | 0.039 |
| ELK1 | 3 | 72,960 | 1000 | 1.17 [0.87, 1.37] | 1.34 [1.01, 1.64] | 0.040 |
| GBX2 (20 nt, 17,135 / 99,813) | 2 | 3,040 | 1000 | 0.97 [0.74, 1.32] | 1.02 [0.76, 1.38] | 0.034 |
| GBX2 | 3 | 72,960 | 1000 | 1.34 [0.95, 1.52] | 1.54 [1.14, 1.77] | 0.040 |
| HNF4A (20 nt, 17,019 / 5,987) | 2 | 3,040 | 1000 | 0.78 [0.52, 1.19] | 0.88 [0.58, 1.29] | 0.007 |
| HNF4A | 3 | 72,960 | 1000 | 1.06 [0.72, 1.29] | 1.29 [0.93, 1.74] | 0.011 |
| ALX3 (20 nt, 9,752 / 7,278) | 2 | 3,040 | 1000 | 0.71 [0.45, 0.91] | 0.74 [0.50, 0.99] | 0.006 |
| ALX3, repeat (other seed) | 2 | 3,040 | 10000 | 1.03 [0.93, 1.12] | 1.12 [1.02, 1.22] | 0.006 |
| ALX3 | 3 | 72,960 | 1000 | 1.05 [0.68, 1.29] | 1.42 [0.94, 1.81] | 0.013 |
| ATF7 (30 nt, 11,912 / 99,628) | 2 | 6,960 | 1000 | 0.97 [0.68, 1.29] | 1.05 [0.73, 1.34] | 0.030 |
| ATF7 | 3 | 259,840 | 1000 | 1.12 [0.71, 1.47] | 1.31 [0.83, 1.74] | 0.073 |
| BARHL2 (40 nt, 15,033 / 60,281) | 2 | 12,480 | 1000 | 1.01 [0.69, 1.41] | 1.07 [0.70, 1.47] | 0.024 |
| BARHL2 | 3 | 632,320 | 1000 | 1.16 [0.94, 1.49] | 1.38 [1.04, 1.73] | 0.115 |

The one-hot correlation is worth essentially nothing at k = 2 (ratio 1.0) and about 1.3–1.5×
at k = 3. In the randomised libraries, different sites are nearly independent, and the 1-df
tests on the channels of one site pair are only weakly correlated: "letter vs rest" tables
of different letters share little information. The single interval that excluded 1 (ALX3,
k = 2, J = 1,000: 0.74) was Monte Carlo noise. A repeat with J = 10,000 and a different seed
gives 1.12 [1.02, 1.22]. As derived in B, a ratio below 1 cannot hold for the exact p.

### C.3 1000 Genomes EUR (plain g2, no phenotype)

Data are 842 EUR haplotypes, the first 1,000 chr21 SNPs with MAF ≥ 0.05 from the
`human_ld.py` cache. They are used to try the two label-free schemes of B. The table shows
what each scheme would give. Neither is a valid FWER procedure on these data (B).

| k | window | scheme | n_testable | full-Tarone j | J | WY / Bonf (exact) [95 % MC] | WY / full Tarone (exact) | WY / Bonf (asymptotic) | M_eff / n_testable | median Tarone j in replicates |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 50 | per-site permutation | 48,725 | 48,725 | 1000 | 1.37 [0.99, 1.90] | 1.37 | 1.01 | 0.73 | 48,725 |
| 2 | 50 | Markov bootstrap | 48,725 | 48,725 | 1000 | 0 (invalid: the chain has pairwise LD) | – | – | – | 48,332 |
| 3 | 30 | per-site permutation | 122,784 | 35,968 | 1000 | 0.81 [0.55, 0.98] | 0.24 | 0.91 | 1.24 | 346,820 |
| 3 | 30 | Markov bootstrap | 122,784 | 35,968 | 1000 | 4.91 [3.81, 6.74] | 1.44 | 5.51 | 0.20 | 206,363 |

A k = 2 ratio of 1.37 under per-site permutation is the discreteness of the exact p in
dense independent tables. The asymptotic ratio is 1.01, as expected for nearly independent
pairwise tests.

### C.4 FWER on synthetic nulls with correlated tests, and power

Each design has M = 1,000 samples, and every candidate of a window topology is tested. Each
dataset gets its own WY threshold from J = 400 permutations of its own labels. It rejects
if its observed family minimum is at or below that threshold. FWER is the fraction of
datasets with a rejection, given with its Clopper–Pearson 95 % interval. Strong LD means a
lag-1 correlation of 0.8 (frequencies 0.15–0.5).

| design | datasets | tests | FWER WY asym | FWER WY exact | FWER Bonf asym | FWER Bonf exact | FWER full Tarone | median WY/Bonf asym | median WY/Bonf exact | median WY/Tarone exact |
|---|---|---|---|---|---|---|---|---|---|---|
| C-null-k2: both groups one LD chain | 500 | 780 | 0.056 [0.038, 0.080] | 0.052 [0.034, 0.075] | 0.046 | 0.028 | – | 1.26 | 1.86 | – |
| C-null-k3: same, k = 3 | 500 | 1,724 | 0.030 [0.017, 0.049] | 0.032 [0.018, 0.051] | 0.030 | 0.010 | – | 1.21 | 3.41 | – |
| C-part-k2: groups differ in allele frequencies only | 500 | 780 | 0.044 [0.028, 0.066] | 0.044 [0.028, 0.066] | 0.052 | 0.030 | – | 0.91 | 1.41 | – |
| C-part-k3: groups are different LD chains | 500 | 1,643 | 0.046 [0.029, 0.068] | 0.036 [0.021, 0.056] | 0.044 | 0.016 | – | 0.85 | 2.23 | – |
| C-strata-k2: 2 populations as strata, label 75/25 confounded with population, permuted within strata (two runs pooled) | 1000 | 780 | 0.055 [0.042, 0.071] | 0.053 [0.040, 0.069] | 0.060 | 0.038 | – | 0.92 | 1.49 | – |
| C-strataX-k2: same data as the second C-strata run, permuted ignoring strata | 500 | 780 | 0.068 [0.048, 0.094] | 0.070 [0.049, 0.096] | 0.068 | 0.046 | – | 0.92 | 1.47 | – |
| P-site-k3: LD chain, per-site permutation | 500 | 1,729 | 0.028 [0.015, 0.047] | 0.026 [0.014, 0.044] | 0.028 | 0.022 | 0.024 | 0.91 | 1.26 | 1.23 |
| P-boot-k3: LD chain, fitted-chain bootstrap | 500 | 1,726 | 0.052 [0.034, 0.075] | 0.044 [0.028, 0.066] | 0.034 | 0.024 | 0.024 | 1.40 | 2.22 | 2.14 |

- Every valid scheme holds the FWER at 5 % within Monte Carlo error (0.026–0.056).
- With strata, permuting within strata is the exchangeable scheme. In this design, permuting
  across strata was not measurably worse on the same 500 datasets (0.070 vs 0.062). The
  stratified contrast test is conditional on per-cell margins, so it barely notices how
  labels are spread over strata. Within-strata permutation is still the one with a
  guarantee, and it costs nothing extra.
- On the same data the asymptotic χ² Bonferroni itself rejected 0.068. This is the sparse
  per-stratum cell effect, not a WY effect.
- The asymptotic ratios below 1 in C-part and C-strata are the WY procedure correcting the
  anti-conservative χ² tail of sparse tables. The permutation calibrates whatever statistic
  it is given.

**Power** (planted 3-way terms; WY computed on the same data; rejection means the planted
tuple's family minimum crosses the threshold, here equal to "any rejection"; 200 datasets):

| design | WY asym | WY exact | Bonf asym | Bonf exact | full Tarone |
|---|---|---|---|---|---|
| C-pow-k3: k = 3 term in group 1 only, LD background, contrast | 0.395 | **0.410** | 0.380 | 0.290 | – |
| P-pow-k3: k = 3 term, LD chain, plain g2, fitted-chain bootstrap | 0.505 | 0.490 | 0.485 | 0.455 | 0.455 |

These synthetic families are small (about 2,000 tests) and only mildly correlated. The power
gain on real dense data follows from the threshold shift in z.

- **Yeast, k = 2.** At 7,055 markers the z threshold moves from 6.00 to about 5.38 (median
  ratio 38). An interaction whose expected z equals the Bonferroni z gains power from 50 %
  to about 73 %. At 28,220 markers z moves from 6.43 to 5.56, and power goes from 50 % to
  81 %.
- **Yeast, k = 3 at 1,000 markers.** z moves from 6.30 to 6.03, and power goes from 50 % to
  61 %.
- **SELEX.** z moves by less than 0.1: no practical gain.

These power numbers are inferred from the threshold shift (normal approximation), not
simulated on the real data.

## D. Cost

### D.1 Time per permutation (measured; median of 5; CPU = 6 threads)

| case | tests | CPU prototype (top 30 + exact) | CPU top-1 only | GPU prototype | GPU top-1 | CPU candidates bound-skipped |
|---|---|---|---|---|---|---|
| yeast k = 2, 5,000 markers | 12.5 M | 0.435 s | 0.412 s | 0.016 s | 0.012 s | 96.5 % |
| yeast k = 2, 28,220 markers | 398 M | 13.2 s | 12.8 s | 0.137 s | 0.132 s | 96.8 % |
| yeast k = 3, 300 markers | 4.46 M | 0.112 s | 0.114 s | 0.012 s | 0.009 s | 99.9 % |
| yeast k = 3, 1,000 markers | 166 M | 4.20 s | 4.03 s | 0.096 s | 0.093 s | 99.99 % |
| yeast k = 3, 2,000 markers | 1.33 G | (not run; about 33 s from the M14 rate) | – | 0.68 s | – | – |
| SELEX ELK1 k = 2 | 3,040 | 0.033 s (engine 0.001 s) | 0.006 s | 0.036 s (engine 0.005) | 0.011 s | 23–50 % |
| SELEX ELK1 k = 3 | 72,960 | 0.033 s (engine 0.018 s) | 0.021 s | 0.041 s (engine 0.024) | 0.029 s | 84–92 % |
| 1000G k = 3 W = 30, bootstrap replicate | 426,010 | 0.016 s scan (+ chain sampling) | – | (Tarone is CPU-only) | – | – |

**Projected totals for 1,000 permutations** (prototype rates):

| case | CPU | GPU |
|---|---|---|
| yeast k = 2, 5,000 markers | 7 min | 16 s |
| yeast k = 2, all markers | 3.7 h | 2.3 min |
| yeast k = 3, 1,000 markers | 70 min | 1.6 min |
| yeast k = 3, 2,000 markers | about 9 h | 11 min |
| SELEX | 30–40 s on either device (Python overhead dominates) | |

### D.2 What an in-kernel implementation saves (inferred from the timings)

- **Python and setup overhead.** Building the contrast cells and the call itself cost about
  0.03 s per permutation. That is 25–30× the engine time on small scans (SELEX k = 2) and
  negligible on large ones.
- **Reused genotype bit-planes and batched permutations.** Per candidate, the pooled cell
  masks (2^k ANDs per word) are built once. Each permutation then needs only group-1 counts
  (2^k popcounts of `cell & perm_mask` over M/64 words) and the bound check.
  - On the CPU the bound already skips 96.5–99.99 % of full solves, so per-permutation cost
    is mostly counting.
  - Batching B permutations per loaded tuple amortises the column loads and the cell-mask
    construction. Estimated gain at most about 2× (not measured).
  - On the GPU the same batching keeps the cell masks in registers. Estimated gain 1.5–3×
    (not measured). The GPU kernels do not bound-skip today.
- **Decreasing threshold (FastWY-light).** For the maxT statistic this is what the existing
  top-K bound skip already does per permutation: top-1 runs at the same speed as top-30, so
  little is left to gain.
  - For exact-p minP, a cross-permutation threshold needs a contrast p_min. Moreover, the
    FastWY ψ skip relies on ψ not changing under permutation; HGSSE's per-group tables do
    change, so only a pooled-table bound would do. The gain of this route is unknown.
- **Conclusion.** The big win is already there: re-scanning on the GPU costs 0.01–0.7 s per
  permutation for 10⁷–10⁹ tests. A Python-level driver is good enough for a first version.

### D.3 Build cost and API (inferred)

- **API.** `scan(..., contrast=labels, fwer="permutation", n_perm=1000, perm_seed=0)`.
  `strata=` restricts the permutation to within strata. It raises `ValueError` without
  `contrast=`, with an explanation (no exchangeable unit).
  - Outputs: `Hits.log10_p_wy`, the adjusted p = (1 + #{permutation minima ≤ p}) / (J + 1).
    Also `meta["wy"]`: J, threshold, Monte Carlo interval, statistic (`"exact_minP"` or
    `"maxT"`), K′, and the per-permutation minima.
  - Also `ScanResult.wy_threshold(alpha)`, to re-solve at another α without re-scanning.
- **Phase 1: driver (CPU and GPU).** New `python/hgsse/wy.py` (permutation generator within
  strata, threshold rule, Monte Carlo interval, adjusted p), wired into
  `python/hgsse/scan.py` and `python/hgsse/contrast.py` (building `ContrastStrata` from
  permuted labels without re-sorting the genotypes, where possible). Plus tests (FWER on
  small nulls, CPU and GPU identical minima, strata) and docs (API.md, STATISTICS.md).
  About 2–3 agent-days.
- **Phase 2: in-kernel batched permutations.** Changes `src/core/scan_cpu.cpp`
  (`contrast_candidate` loop over B permuted group masks; per-permutation running max and
  top-K′ buffers), the CUDA contrast kernels (`src/cuda/kernels*.cu`; per-block reduction
  per permutation, then atomicMax on a J-vector), `src/bindings/module.cpp`, and the scan
  spec. CPU first, then GPU. About 4–6 agent-days. Worth it only if Phase 1 shows the
  overhead matters for the target workloads (small, many-permutation scans).
- **Phase 3 (optional): contrast p_min.** Tarone for contrast; it certifies the exact-p
  minP buffer and enables FastWY-style skipping. About 2–3 agent-days, research risk.

## E. Validations that would need re-running or extending

- `validation/head_to_head.py` (M14): add the WY column to the yeast detection and GAMETES
  results. The yeast gain is the headline.
- `validation/selex_contrast.py` (M9b) and `validation/contrast_m15.py`: contrast
  significance counts.
- `validation/gb1_contrast.py`: also a contrast scan. Not used in this investigation
  (excluded dataset), but its counts would change.
- `validation/strata_m11.py`, where contrast is used with strata: within-strata permutation.
- `validation/audit_stats.py`: the top-K buffer rule. Add the per-permutation K′ rule and
  the depth at which the exact-p minimiser sits.
- `validation/tarone.py`: add WY versus Tarone on the plain-g2 nulls only if a bootstrap
  diagnostic is ever added. Otherwise unchanged.
- New: `validation/wy.py`, a gate on FWER over synthetic correlated nulls (the designs of
  C.4) and real-label nulls, plus CPU/GPU parity of the permutation minima.
- Not affected (plain g2 or strata only): `human_ld`, `human_strata`, `coalescent`, `yeast`
  (relatedness), `twins*`, `msa*`, `hgdp_*`, `epistasis`, `higher_order_controls`,
  `allocator*`.

## Measured versus inferred, and what was not verified

- **Measured.**
  - Every ratio, Monte Carlo interval, FWER, power and time in tables C.1–C.4 and D.1.
  - The yeast 19-trait counts.
  - The competitor algorithms, read from their source.
- **Inferred.**
  - The power gain on real data, from the threshold shift in z.
  - The in-kernel savings (≤ 2× CPU, 1.5–3× GPU).
  - The build estimates in agent-days.
  - The claim that the 1000 Genomes bootstrap number is not an FWER statement. This rests
    on the testable counts of the replicates (206,363 vs 35,968).
- **Not verified.**
  - The exact-p minimum per permutation is taken over the top 30 by G². The deepest
    minimiser seen was rank 8, but no certificate exists. A missed smaller p would make the
    threshold slightly too loose.
  - Yeast segregants include tetrad siblings. Label exchangeability assumes the binarised
    trait has no family-level batch structure; this was not checked. Permuting within
    families is possible but very restrictive with families of 4.
  - The yeast 19-trait run uses J = 200 per trait, so each trait's threshold has a wide
    interval (a factor of 2–10). The counts of the four traits that gained hits are
    sensitive to that.
  - The k = 3 yeast run at 2,000 markers has J = 300.
  - More than two groups were not simulated.
  - Partial nulls with strata were not simulated beyond the one design.
  - No contrast p_min exists, so "WY / Tarone" for contrast could not be measured. Contrast
    has only the minimal testable count, which equals the evaluated count here.
