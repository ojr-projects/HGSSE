# Statistical notes

This document covers what HGSSE's scores and p-values measure, what they assume, and where
they are known to fail. The numbers quoted come from the test suite (test names given) or
from measurements on synthetic data described here. **Nothing has yet been validated on
real data.**

## Setting and notation

A candidate is a set of k binary columns (k = 2..6) observed in M samples. Its data is the
**cell table** `c_x`, the number of samples showing the bit pattern `x ∈ {0,1}^k` (bit j is
the value at site j, with sites in locus order). The table has 2^k cells that sum to M.
Hits report it as `table`, an (n, 2^k) array indexed by `x` read as a binary number with
site 0 as the least significant bit.

The samples are assumed to be independent draws from one distribution (exchangeable). All
the p-values below rest on that assumption; see [Limitations](#limitations).

## `g2`: the k-way interaction likelihood-ratio test

### The model

Write the expected cell counts of a 2^k table as a saturated log-linear model:

    ln m_x = Σ_{T ⊆ {1..k}} λ_T · Π_{j ∈ T} e_j(x),   e_j(x) = +1 if bit j of x is 1, else −1

There is one term per subset T of sites: λ_∅ (overall size), k main effects (allele
frequencies), pairwise terms (LD between pairs), and so on up to the single top-order term
λ_{1..k}, the **k-way interaction**. `g2` tests

    H0: λ_{1..k} = 0     (no k-way interaction)

and leaves every lower-order term free. Frequencies, pairwise LD and every (k−1)-way
dependence are nuisance parameters. They may take any values under the null.

### The one-dimensional family

Let `s_x = (−1)^(k − popcount x)`. This is the sign of the k-way term in cell x: +1 for the
all-ones cell, and +1 for every cell with an even number of zeros. Two tables have the same
(k−1)-way margins, and hence the same lower-order sufficient statistics, exactly when they
differ by a multiple of `s`. Every table with the observed margins is therefore

    m(δ) = c − δ·s,    δ in the open interval (−min_{s_x=−1} c_x, min_{s_x=+1} c_x)

The maximum-likelihood fit under H0 is the member of this family with no k-way term, that
is, `Σ_x s_x ln m_x(δ) = 0`. The left side is strictly decreasing in δ, so the root δ* is
unique. It is found by bracketed Newton iteration in double precision. The statistic is

    G² = 2 Σ_x [ c_x ln(c_x / m_x) − c_x + m_x ]        (zero cells contribute m_x)

Under H0, with all expected cells large, **G² ~ χ²₁**. This holds whatever the values of
the lower-order terms: LD of any strength among the k sites, unequal frequencies, or
(k−1)-way dependence. The constrained model has exactly one parameter fewer than the
saturated one. This is why `g2` is the primary score. It answers the question "is there
association among these k sites beyond what their (k−1)-way structure explains?"

Synthetic checks:

- A Markov chain along sites, which has strong pairwise LD and no higher-order terms, gives
  `g2` with mean ≈ 1 and a 5 % rejection rate within binomial error
  (`test_ld_chain_triple_coinfo_nonzero_but_g2_null`).
- On LD backgrounds with M = 2000, k = 3, 4 and MAF 0.2–0.5, the asymptotic p-values of
  random candidates pass a Kolmogorov–Smirnov uniformity test and reject at 5 % within
  4 standard errors (`test_random_candidate_pvalues_uniform`).
- On LD-only datasets (M = 1000, k = 3 and 4), Bonferroni-level false positives stay within
  the binomial bound for a 5 % family-wise rate (`test_null_fwer_bonferroni_comfortable`).

### What `delta` and `z` mean

- **`delta` (δ\*)** is in samples. The observed table is the no-interaction fit plus
  δ\*·s: `c = m(δ*) + δ*·s`. Each +1 cell holds δ\* more samples than the no-interaction fit,
  and each −1 cell holds δ\* fewer. `|δ*|/M` is an effect size on the scale of sample
  fractions. A planted interaction that moves `D` samples per cell (see
  `hgsse.synth.plant_xor`) gives δ\* ≈ D. The sign of δ\* equals the sign of the observed
  k-way log-linear coefficient, `2^-k Σ s_x ln c_x`. For k = 2, positive δ\* means positive
  association (excess of 00 and 11). For k = 3, it means an excess of patterns with an odd
  number of ones.
- **`z` = sign(δ\*)·√G²** is the signed score. Under H0 it is approximately standard
  normal. Histograms bin z, and every quantile of G² is the square of the same quantile of
  |z|.
- **Unidentifiable tables.** If both a +1 cell and a −1 cell are empty, the feasible
  interval is empty and there is no finite no-interaction fit with the observed margins.
  Such tables get `g2 = delta = z = 0` and the flag `unidentifiable = True`. They are not
  tests. They are excluded from `lambda_gc` and from the local null. On sparse data
  (low MAF, strong LD, k ≥ 4) they can be the majority of candidates. Every g2 scan counts
  them (`n_unidentifiable`, exact on both devices whatever the bound skipping or screening)
  and reports `n_testable = n_evaluated − n_unidentifiable`. They still count in
  `n_evaluated` for the asymptotic Bonferroni columns, which is slightly conservative.

`g2` is two-sided and has no preferred direction. A large value says the k-way term is
non-zero. It does not say the interaction is XOR-shaped, or what produces it.

## `coinfo`: reported, not used for ranking

Co-information is `I = Σ_{∅≠T⊆S} (−1)^(|T|−1) H(T)` in bits (plug-in entropies,
0·log 0 = 0). For three sites it equals `I(X;Y) − I(X;Y|Z)`. It mixes pairwise structure
into the score, so it is large under plain LD with no interaction at all.

Measured on 200 replicate datasets of M = 1000 samples each:

| data | mean co-information | mean G² |
|---|---|---|
| 3-site Markov chain, frequency 0.3, lag-1 correlation 0.9 (no 3-way term) | +0.49 bits | 1.05 (null) |
| 3-site Markov chain, frequency 0.3, lag-1 correlation 0.6 | +0.09 bits | 1.21 |
| 3 balanced independent sites with a 50 %-strength XOR planted (parity holds in 75 % of samples) | −0.19 bits | 264 |

The null LD chain has a larger |co-information| than a strong genuine interaction. In the
decoy test (`test_decoy_gate`), an LD background contains cliques of near-duplicate sites
and one planted 3-way XOR. `g2` ranks the plant first with no decoy tuple in its top 10.
Ranking by |co-information| puts every decoy tuple above the plant. For this reason
`coinfo` is annotated on every hit but should not be used as a significance score.

## `parity`: a raw screen

`parity` is the Walsh coefficient `w = (1/M) Σ_x (−1)^popcount(x) c_x = 1 − 2·P(XOR of the
k bits = 1)`, and the scan score is |w|. It needs one XOR and one popcount per word, which
makes it the fastest metric (about 10¹⁰ evaluations/s on the GPU). It is **confounded by
allele frequencies and LD**. Independent sites with frequencies f_j have
`E[w] = Π (1 − 2 f_j)`, so three independent sites at frequency 0.2 give w ≈ 0.22 with no
interaction of any kind. Pairwise LD also moves w. Treat parity as a pre-screen. If you use
it, rescore the retained candidates with `g2`; every hit is annotated with `g2` anyway.

Note the sign convention: `parity` uses `(−1)^popcount(x)`, while `g2` uses
`s_x = (−1)^(k − popcount x)`. They agree for even k and are opposite for odd k.

## p-values

### Asymptotic

`log10_p` is the χ²₁ survival function at G², computed as `2Φ(−√G²)` in log space so that
values far below 10⁻³⁰⁸ remain finite. It is exact asymptotically. With sparse cells it can
be badly anti-conservative; see [Sparse cells](#sparse-cells).

### Exact conditional

`log10_p_exact` conditions on the (k−1)-way margins, which are the sufficient statistics of
the nuisance parameters. Given those margins, the only free quantity is the integer `u` in
`c − u·s ≥ 0`, and under H0

    P(u) ∝ Π_x 1 / (c_x − u·s_x)!

The two-sided p-value sums `P(u)` over all u with `P(u) ≤ P(0)·(1 + 10⁻⁷)`. Since this is
the same conditioning that makes the test exact, it is valid at any sample size and for any
lower-order structure. Being discrete, it is conservative. It is computed for retained hits
only, and its cost grows with the support size (the smallest cell of each sign). It is not
monotone in G², so ranking by G² and filtering by exact p are different operations.

## Multiple testing

- **Bonferroni** (`log10_p_bonf`, `log10_p_exact_bonf`) multiplies by `n_evaluated`, the
  exact number of valid candidates scored (holes in the rank space and candidates touching
  filtered columns are not counted). Overlapping tuples and LD make the tests positively
  dependent, so Bonferroni is conservative. On LD-only synthetic nulls the number of
  datasets with any Bonferroni hit stays within the binomial bound for a 5 % family-wise
  rate (`test_null_fwer_bonferroni_comfortable`).
- **Testable count** (`log10_p_exact_testable_bonf`): the exact p multiplied by
  `n_testable`. An unidentifiable table has a one-point conditional support given its
  (k−1)-margins, so its exact p is 1 and it can never reject; dropping it from the count is
  valid (Tarone's argument). It is equally valid for the asymptotic p (such tables score 0),
  but the asymptotic columns keep `n_evaluated` by choice. Full Tarone (counting only
  candidates whose smallest attainable exact p is below the threshold) would recover more
  at k ≥ 4 and is not implemented.
- **Retention by significance** (`scan(max_log10_p_bonf=t)`): converted to the score
  threshold at which the χ²₁ (g2, strata `"common"`) or χ²_{n_inf} (strata `"sum"`, whose
  score is already `−log10 p`) Bonferroni p over `topology.count(L, c)` equals 10^t. That
  count includes candidates with invalid columns, so it is an upper bound on `n_evaluated`
  and the cut is slightly strict. The cap `top_k` still applies; `truncated` says whether it
  bit (more candidates qualified than were kept).
- **Benjamini–Hochberg on a retained tail** (`log10_q_bh`, `bh_exact`). The scan keeps only
  its top-K, so the other `n − K` p-values are known only by count. HGSSE applies the BH
  step-up formula to the retained p-values with the true total `n`. The result is always a
  valid **upper bound** on the BH adjusted value, so rejections at `q ≤ α` are valid BH
  rejections. For a `g2` scan with asymptotic p-values the retained set is a prefix of all
  p-values (p is monotone in the score), and then the value is **exact** whenever it is at
  most the largest retained p-value. `bh_exact` marks those rows. For `coinfo` and `parity`
  scans, and for the exact p-value, every value is only an upper bound. BH controls FDR
  under independence or positive dependence (PRDS). Overlapping candidate tuples are
  plausibly positively dependent, but this has not been proven for this setting.
- The tuner reports the Bonferroni z threshold `z_N` and a detectable parity strength
  `ε ≈ z_N / √M` (balanced cells) as a rough power guide. Since M7.11 `N` is, by default
  (`count="testable"`), the **estimated testable count**, not the candidate count: a
  pre-flight (`hgsse.tuner.testable_fraction`) scores a seeded random sample of
  candidates of each configuration (2,000 by default; all of them when there are fewer),
  in the scan's mode (complete-case counting, sample strata), and applies the scan's
  unidentifiability rule. The testable share `x / n` of the sample gives
  `N̂ = C · x / n_in` (`C` in-bounds candidates, `n_in` drawn) with a 95 % Wilson interval,
  and the fraction `n_testable / n_evaluated` with its own Wilson interval. This matches
  the scan's `log10_p_exact_testable_bonf` and the allocator's default `count="testable"`;
  `count="evaluated"` uses the estimated `n_evaluated` (the count of `log10_p_bonf` /
  `log10_p_exact_bonf`, which the scan keeps for the asymptotic columns), and
  `count="candidates"` the pre-M7.11 rule. Counting testable candidates is selection-safe
  for the exact conditional p: whether a table is identifiable depends only on its
  (k − 1)-way margins, never on the tested term. The caveat recorded for the allocator
  applies here too: a k-scan's testable count depends on (k − 1)-way margins, which for a
  (k − 1)-tuple are its whole table, so across orders the counts are not strictly
  ancillary for lower-order tests; `count="evaluated"` is the data-free alternative. When
  the estimated testable fraction at an order is below 10 % (`testable_warn`), the tuner
  warns that most candidates at that order are not tests. On 39 synthetic designs (k = 2–5,
  dense LD, rare sites, short sequences, strata, complete-case, window / split / dilated)
  the interval covered the fraction the full scan measured in all 39 (19 with a fraction
  strictly between 0.01 and 0.99; largest error 0.020; `bench/preflight_testable.py`).

## Empirical nulls

### Global inflation factor (`lambda_gc`)

With `histogram=True`, the scan records the signed z of every candidate.
`lambda_gc = median(G²) / 0.4549`, where 0.4549 is the median of χ²₁. Unidentifiable tables
are removed first, and the median is interpolated within its bin. A value near 1
means the bulk of the candidates behaves like χ²₁. `log10_p_gc` is the χ²₁ tail at
`G²/λ`, with λ < 1 treated as 1, as in genomic control. `lambda_gc` summarises the bulk.
It says little about the extreme tail, and it does not separate sparse-cell inflation from
structure. `lambda_q95 = Q95(G²) / 3.841` is reported next to it (same exclusions): sparse
cells inflate the median more than the tail, so on calibrated nulls at k = 3–5 the median
reads 1.3–2.7 where `lambda_q95` reads 1.0–1.1; the local null uses the 95th percentile.

**CPU and GPU.** The scan runs on either engine (`device="auto"`, the default, picks one;
see `docs/API.md`). Hits (loci, columns, scores, p-values), `n_evaluated` and the
unidentifiable count are identical on both. The g2 histogram, and so `lambda_gc`,
`lambda_q95` and the per-stratum and local lambdas, agrees only to tolerance: the GPU bins
a float32 z, and a candidate within ~10⁻⁴ of a bin edge can land in the neighbouring bin.
Compare lambdas across devices with a tolerance, not exactly; `result.device` records the
engine that ran.

**Histogram range and censoring.** The histogram has 480 bins of width 0.05 over
|z| < 12 and 50 tail bins per sign (edges 12, 14, 16, 20, 24, 28, 32, 40, …, 65536, each
14–25 % wider than the last), so quantiles stay estimable up to G² ≈ 4.3·10⁹ (interpolated
linearly in |z| within a bin). Only a quantile in the overflow bin (|z| ≥ 65536) is
unknown; its lambda is reported as the lower bound 65536²/Q_q(χ²₁) and flagged
(`lambda_gc_censored`, `lambda_q95_censored`, per-stratum `lambda_censored`, per-hit
`lambda_local_censored`). Before M7.1 the histogram ended at |z| = 12, and λ silently
saturated at 316.5 (median) and 37.5 (q95).

### Local empirical null (`local_null=True`, "k-twins", site-side)

The scan also counts every candidate in the histogram of its **stratum**:

- region: the first site's locus divided by `region_size` (by default at most 200 regions);
- MAF bin: the bin of the candidate's lowest-MAF column (default edges 0.1, 0.2, 0.3, 0.4);
- span bin: optional bins of `last locus − first locus`.

Candidates in the same stratum have the same geometry class, nearby loci and similar
frequencies. They are matched controls that the scan evaluates anyway. For each stratum,
`λ = Q_q(G²) / Q_q(χ²₁)` with default q = 0.95. If a stratum has fewer than `min_count`
(1000) candidates, it is widened in the order region×MAF×span → MAF×span → MAF → global.
Each hit gets `lambda_local`, `log10_p_local` (the χ²₁ tail at `G²/λ`, with λ clamped at
≥ 1 unless `allow_deflation`) and its Bonferroni version. `lambda_local` and the
per-stratum `lambda` of `stratum_table()` are reported **unclamped**, so deflation is
visible (e.g. odd orders among related samples), while `lambda_used` shows what the
p-values applied; the clamp means the local null cannot correct deflation.

**Why the 95th percentile and not the median.** Sparse-cell distortion of G² is not a pure
change of scale. On synthetic LD nulls with k = 4–5 and M = 500, the median of G² is
inflated much more (λ ≈ 1.4–2.4) than the upper tail. Median rescaling therefore
over-corrects, to about 2–3 % rejections at nominal 5 %. Rescaling by the 95th percentile
lands near 5 % (`test_sparse_cells_anticonservative_and_fixes`). `lambda_gc` itself remains
the median.

**What it does not do.** It calibrates the *spread* of regional and MAF-dependent inflation.
It cannot correct the bias of one particular tuple. A stratum of 10⁴–10⁶ candidates has
essentially no mass near z ≈ 7, so the local null rescales the asymptotic p-value instead
of estimating a tail probability empirically. For split topologies the region is the first
block's, so the stratum does not describe the background of the far blocks. As shown
[below](#population-structure), it does not control population structure in the Bonferroni
tail.

### Permutation null (`null="block_permute"`, split topologies only)

The locus axis is cut into segments (by default the smallest outer `gap_min`, and at least
one block span), and samples are permuted independently within each segment. Frequencies
and all within-segment structure are preserved exactly, while association between segments
is destroyed. A candidate whose blocks fall in different segments then has independent
blocks. The null tested is therefore **"the blocks are mutually independent"**, which is
much broader than "no k-way interaction". Any association between blocks, including a
plain pairwise association between one site of each block, is "signal" under this null.
Replicates are scanned like the observed data, and the result is an empirical FDR (`efdr`)
for retained hits. With R replicates the estimate is coarse at the top: in pure-null data
the top hit gets eFDR 0 with probability about 1/(R+1). Single-block topologies are
rejected, because no sample permutation preserves a block's pairwise structure while
breaking only its k-way structure. The eFDR counts tail hits as independent: an LD cluster
of retained hits (e.g. 33 EUR k = 2 hits from 2 locus pairs) counts as many discoveries in
the observed list and in the permuted ones alike, so read it per cluster, not per hit.

### Matched local background (`twin_background`, "k-twins", target-side)

**Scope.** Twins calibrate *regional site effects* (LD level, frequency spectrum, data
quality along the sequence) for **pre-specified** targets. They are not a null for hits
found inside LD, and they do not fix pooled ancestry; sample strata do
(`validation/results/twins.md`, M7.6: on the neutral coalescent control 5–352 clumped k = 3
window hits survive pooled twin rescaling, against ≈ 0 expected, because twins match
geometry and per-site MAF but not the LD pattern inside the tuple; on pooled human founders
the pooled-twin λ_q95 is 19.2 at k = 2 without strata and 1.06 with super-population
strata). Matching the twins on the LD inside the tuple (`ld_match`, M7.10) lowers but does
not remove this: on four neutral coalescent seeds 62–128 of 1 335–1 461 index hits survive
without it, 14–92 with `ld_match="r2"` and 4–80 with `ld_match="margins"` (tolerance 0.2,
`max_shift=1000`), against a gate of ≤ 5 (`validation/results/twins_ld.md`).

The stratified local null above pools every candidate of a stratum. The matched local
background works per target instead. For each **target** tuple (scan hits, or any list of
tuples, such as a downstream tool's tuples anchored at known events),
`hgsse.calibrate.twin_background(ds, targets, n_twins=8, ...)` draws up to `n_twins`
**twins** and scores them with the same statistic. Each twin is a control tuple built as
follows:

- **Same geometry.** The twin has the target's exact offset pattern, shifted along the
  locus axis. For multi-block tuples all blocks move by one shift by default;
  `block_shift="independent"` gives each block its own nearby shift.
- **Nearby, not overlapping.** The shift satisfies `min_shift <= |s| <= max_shift`.
  `min_shift` defaults to the block span + 1, so each shifted block is disjoint from the
  original. `max_shift` defaults to `max(200, 2 × span)` per target. Both are capped at
  L − 1. Every twin locus is at least `exclusion` (default 1) loci from every locus of
  its own target. With `exclude_targets="auto"` (the default) no twin locus is a locus of
  any target when the targets cover under 10 % of the valid loci; denser target sets
  (hit lists in a window, alignments, short sequences) would leave few shifts, so there
  twins may sit on other targets' loci. `True` / `False` force either.
- **Short sequences.** When the window spans most of a short sequence (HIVdb: L = 99–318,
  `Window(k, L − 1)`), disjoint shifts do not fit. The default `min_shift` then falls back
  per target from span + 1 to `min(span + 1, max(1, (L − extent) // 4))` and, if that is
  still short, to 1 (overlapping shifts; loci stay distinct). Two triggers (M7.6b, M7.6c):
  fewer than `2 × n_twins` shifts of at least span + 1 fit in the sequence (geometry), or —
  on a short sequence (both sequence ends within 4 × the unwidened `max_shift` of the
  target) whose shift range already reaches both ends — fewer than `2 × n_twins`
  **eligible** shifts (valid columns, MAF match, exclusion; also LD match when asked) at
  the current level. The second matters when many columns are constant or filtered: on
  HIVdb 47–67 % of positions are, so shifts fit geometrically but land on invalid or
  unmatched columns, and with the geometric trigger alone 60 % of targets stayed at level 0
  with 1.3–4 of 8 twins. `min_shift_level` (0 / 1 / 2) records the level, `n_eligible` the
  number of eligible shifts per target (summary in `params["eligible_shifts"]`: quantiles,
  the `2 × n_twins` threshold, the count below it and the levels used). Overlapping twins share the target's
  neighbourhood closely (in LD they are partial copies of the target, see `min_shift`
  under Tuning), so they are a weaker local null. Targets with enough eligible shifts keep
  span + 1, and long sequences are unchanged bit for bit (a small user `max_shift` never
  triggers the fallback). Synthetic gate (L = 100–300, half the columns invalid at random
  or in runs, random pre-specified pairs and triples, 200 null sets per design): k = 3
  finds 4.6–7.5 of 8 twins (38–92 % of targets with ≥ 6), the same as the hand-set
  `min_shift=1, max_shift=L, exclude_targets=False, widen=True`; k = 2 found 2.4–6.1
  (6–67 % with ≥ 6) with the shift range alone, the most any setting finds without
  relaxing the MAF tolerance (hand-set with `widen=True`: 7.4–8.0); z_rank mean within
  ±0.13 and 5 % rejection 1.5–7.5 % in all 24 designs (two LD levels; one design at 1.5 %,
  just under the binomial band, i.e. conservative), although most twins overlap their
  target's span. The opt-in k = 2 tolerance tail (below) finds 7.5–8.0 of 8 twins in the
  same 12 k = 2 synthetic designs (91–99 % with ≥ 6; z_rank mean −0.12 to +0.09, 5 %
  rejection 3.0–7.5 %), but its aggregate was anti-conservative on real data (HIVdb) and on
  rare-variant nulls (MLST, mitochondrial genomes), so it is not the default (M7.6e).
- **Frequency-matched.** Each twin column's MAF is within `maf_tol` of the corresponding
  target column's (absolute, relative, or the same MAF bin). The channel is preserved, and
  invalid columns are never used.
- **Distinct and identifiable.** Twins are distinct tuples. Unidentifiable twins (g2 = 0
  by convention) are replaced by the next eligible shift, in rounds: the candidate pool
  doubles until `n_twins` identifiable twins are found or the eligible shifts run out
  (before M7.6b the pool was fixed at `n_twins + n_twins // 2 + 2`, which left k = 4
  targets under strong LD with 0–3 twins although hundreds of identifiable shifts existed;
  `validation/repro/repro_twin_pool_shortfall.py`). Unidentifiable targets are left out of
  the aggregate.
- **Deterministic and nested.** Shifts are taken in a pseudo-random order hashed from the
  seed, the target's columns and the shift. The twins are the first `n_twins` eligible,
  identifiable shifts in that order, so the result does not depend on the target's
  position in the list, and at the same widening level the first n twins are the same for
  every larger `n_twins`.

Some targets have fewer than `n_twins` eligible twins. They keep what exists and are
flagged as `shortfall`. With `widen=` the shift range (and, if asked, the MAF tolerance) is
widened step by step for those targets, and the level used is recorded as `widen_level`.
The default `"auto"` widens only the **shift range** at k ≥ 4 (levels ×2, ×4, ×8, ×16 of
`max_shift`, capped at L − 1), at k = 3 the same followed by two tolerance levels (×2, ×4)
as a last resort for every target still short of twins after ×16 (in practice short
sequences, sequences with many invalid columns, short segments), and at k = 2 the shift range only (×2, ×4; M7.6c),
and only for targets on a short sequence (both ends within 4 × `max_shift`) whose range
does not yet reach both ends; longer k = 2 sequences are never widened. An explicit
sequence of levels applies as written to every target that is short of twins, at any k and
on any sequence length (`params["widen_scope"] = "all"`). `widen=True` keeps the M7.6b
levels `(2, 1), (2, 2), (4, 4)`.

**The k = 3 tolerance exception is empirical: what loosening the frequency match does**
(owner decision 2026-12-18, plan §21.6; evidence consolidated in plan §21.8; kept again on
2026-12-19 after two unification investigations, plan §21.9: dropping the tolerance levels
passes calibration but cuts k = 3 power from 0.61 to 0.45 where twins are scarce, and the
order-specific rules have separate causes, `validation/results/twins_unify_confirm.md`). Under
`search="staged"` the default `widen="auto"` loosens the MAF match only at k = 3, and only as a last resort; at k = 2 the same kind of
loosening is the opt-in `WIDEN_K2_TOLERANCE_TAIL`; at k ≥ 4 it is never automatic. Gate per
null design throughout: z_rank mean within ±0.15 and 5 % rejections inside the exact binomial
95 % range; 200 or 250 random pre-specified target sets per design, 1,000 further disjoint sets
where an arm failed (rule fixed in advance). Δz = z_rank(loosened arm) − z_rank(tight arm) on
the same targets: k = 3 defaults against shift-only `((2,1),(4,1),(8,1),(16,1))`, the k = 2
tail against the k = 2 defaults. "Loosened" = share of the used targets with at least one twin
whose MAF differs from the target's by more than `maf_tol` in some column (HIVdb records only
the share of targets at a tolerance level). A comparison in which an arm uses fewer than 5
targets per set is *degenerate* (p_rank can rarely fall below 0.05, so both arms read "low"
whatever the bias) and is left out of the verdicts. The phylogeny-null figures below are from
the reproducible rebuild of 2026-12-19 (single-threaded FastTree, one-thread IQ-TREE / AliSim
with explicit seeds; plan, "Reproducible phylogeny nulls"); several per-design results moved
against the earlier, multi-threaded build, which is why individual designs are quoted with
care: on the nulls whose tree is a FastTree tree, the sign of the k = 2 tail's shift on a given
design is not robust to the tree estimate.

*Established:*

1. **k = 3 defaults: no gated null design has failed anti-conservatively**, in every data
   type that can exercise the loosening (table below, 68 gated designs). The failures are on
   the conservative side: the 3uyi phylogeny null (z_rank −0.183, 34 of 1,000, range 37–64;
   shift-only on the same targets +0.016, 64) and two pathogen designs that are degenerate.
2. **The k = 3 loosening is not neutral, and it does not only lower z_rank.** It lowers it on
   the 3uyi phylogeny null (Δz −0.20; the other three fold-switch nulls −0.04 to +0.04)
   and on MLST pgm (−0.134 ± 0.066), and it raises it, inside the gate, on the Pfam PDZ seed
   null (+0.149 ± 0.053, z_rank +0.117) and on the compact chrMT permutation null (+0.106 ±
   0.017 at 1,000 sets, z_rank +0.106; 14 of 200 rejections at 200 sets). The earlier
   statement that the tolerance levels never move z_rank up at k = 3 (plan §21.6) is
   superseded; on HIVdb the arm means already differed by −0.04 to +0.13.
3. **The k = 2 tail is anti-conservative on several data types and stays opt-in.** It goes
   **up** on HIVdb (z_rank +0.14 to +0.66, 5 of 9 designs above the range in the M7.6d run,
   plan §20.4), on Neisseria MLST (Δz +0.09 to +0.49 in 5 of 7 loci; abcZ, adk, fumC above
   the range at 1,000 sets, 73–124 rejections against at most 64), on mitochondrial genomes
   wherever twins exist (chrMT `min_maf` 0.01 permutation and compact designs: Δz +0.29 to
   +0.36, all three above the range) and on the Pfam SH3_1 full phylogeny null (+0.099 ±
   0.019, 71 of 1,000, above the range) and WW full (+0.150 ± 0.050, inside); **down** on Pfam
   WW seed (−0.175 ± 0.024, below the range), on MLST gdh (−0.082 ± 0.015) and on the
   simulated fold-switch phylogeny nulls (difference of arm means −0.15 to −0.20 on three of
   four; 3uyi and 4aal below the range at 1,000 sets); about **neutral** on Pfam PDZ and
   zf-C2H2 (−0.07 to +0.07), on the 1000 Genomes / coalescent segments and HGDP
   permutations (little or no use: 0–2 %, HGDP `drop_site` 0.1 66 %, Δz ≈ 0) and on the
   synthetic short-sequence chains (z_rank −0.12 to +0.09); **inside the range in all 16**
   gated pathogen designs (SARS-CoV-2 RBD, *P. falciparum* csp / pfcrt, *M. tuberculosis*
   rpoB; Δz −0.14 to +0.11), where twins are scarce (0.2–5.3 of 8 with the tail).
4. **The k = 2 defaults (shift range only) pass in all but one gated design** of these sets
   (HIVdb 9 / 9, `twins_external` 19 / 20, pathogen 16 / 16). The exception is the MLST gdh
   phylogeny null: 66 of 1,000 rejections against at most 64, z_rank +0.050 (inside at 200
   sets, 6 of 200). One design in 20 outside a 95 % range is what chance allows; there is no
   second sign of a bias in the k = 2 defaults, but by the gate it is a failure.

Evidence for the k = 3 exception (`validation/twins_k3_exception.py`,
`validation/twins_external.py`, `validation/twins_external_pathogen.py`, stored
`hivdb_twins.json`; write-ups in `validation/results/`):

| null data | source | designs × sets | loosened | twins / 8 (shift-only) | z_rank mean | Δz vs shift-only | passed |
|---|---|---|---|---|---|---|---|
| synthetic LD chains, L = 100–300, half the columns invalid (M7.6c designs) | `repro_twins_nearest.py` | 14 × 200 | 99–100 % | 4.5–7.5 | −0.11 to +0.12 | not measured | 14 / 14 |
| synthetic triples spanning ≥ 60 % of L = 100–300 | same | 3 × 200 | 65–99 % | 7.8–8.0 | −0.05 to +0.08 | not measured | 3 / 3 |
| HIVdb PI / NRTI / NNRTI, random pre-specified triples | `hivdb_twins.py` | 9 × 250 | 90–99 % at a tol level | 3.8–6.6 (0.5–0.8) | −0.08 to +0.12 | −0.04 to +0.13 (arm means) | 9 / 9 |
| 1000 Genomes EUR / AFR founders, chr21 × chr22 segments of 100 / 300 SNPs | `twins_k3_exception.py` | 3 × 200 (EUR 100: 1,000) | 7–59 % | 7.9–8.0 (5.4–7.8) | −0.11 to −0.04 | −0.02 to 0.00 | 3 / 3 |
| neutral coalescent (OOA, EUR), segments of 100 / 300 SNPs | same | 2 × 200 | 22–80 % | 7.8–8.0 (3.9–7.3) | −0.08 to +0.05 | −0.10, −0.02 | 2 / 2 |
| HGDP chr21 carriers, permuted within sites, `drop_site` 0.1 / 0.3 | same | 2 × 200 | 16–92 % | 3.0–8.0 (0.9–7.3) | −0.06 to +0.00 | −0.06, −0.07 | 2 / 2 |
| AliSim phylogeny nulls of the four cleaned fold-switch MSAs, L = 67–183 | same | 4 × 200 (3uyi: 1,000) | 65–97 % | 7.8–8.0 (2.3–5.1) | −0.18 to +0.06 | −0.20 to +0.04 | 3 / 4 (3uyi low) |
| `twins.py` Q1 coalescent windows (the only Q1 row ≥ 5 %) | `twins.py` | 1 × 250 | 5 % | 8.0 | −0.03 | – | 1 / 1 |
| Pfam SH3 / PDZ / WW / zf-C2H2, full and seed, AliSim nulls (full: FastTree tree; seed: published seed tree), L = 23–77 | `twins_external.py` | 8 × 200 | 90–100 % | 6.3–7.8 (0.6–3.1) | −0.09 to +0.12 | −0.11 to +0.15 (PDZ seed +0.149 ± 0.053) | 8 / 8 |
| Neisseria MLST, 7 loci, AliSim nulls, L = 433–501 | same | 7 × 200 | 95–99 % | 2.7–7.6 (0.5–1.6) | −0.09 to +0.00 | −0.13 to +0.05 (pgm −0.134 ± 0.066) | 7 / 7 |
| 1000 Genomes chrMT, `min_maf` 0.01 by position and compact (valid loci only), permuted within super-population and AliSim | same | 4 × 200 (compact permutation: 1,000) | 46–54 % | 0.5–7.9 (0.3–5.4) | −0.09 to +0.11 | −0.01 to +0.11 (compact permutation +0.106 ± 0.017) | 4 / 4 |
| SARS-CoV-2 RBD nt / aa (Nextstrain; permuted globally / within clade, tree simulation), *P. falciparum* csp / pfcrt nt / aa (Pf7; permuted globally / within population) | `twins_external_pathogen.py` | 11 × 250 (four: 1,000) | 23–97 % | 0.01–0.86 (0.00–0.11) | −0.05 to +0.05 | −0.16 to +0.12 (none beyond 2 SE) | 9 / 11 (2 low; 10 of 11 degenerate) |

Left out as degenerate or untestable at k = 3: chrMT at `min_maf` 0.05 by position (0.01–0.05
twins per target), *M. tuberculosis* rpoB and katG, pfcrt within population and the real
pfcrt alignments (no k = 3 twins). In the pathogen designs the k = 3 comparisons rest on very
few twins: only SARS-CoV-2 RBD aa with global permutation uses at least 5 targets per set in
both arms; the defaults arm alone uses 12–54 targets per set in 7 of the 11 designs, all
inside the range. Stored "k = 3 passes" that do not exercise the exception (loosening used by
under 1 % of used targets): the other `twins.py` Q1 rows (1000 Genomes cross-chromosome and
window tuples, yeast, SELEX background reads), the synthetic long chain, and the slowly
decaying synthetic LD chains (18–53 % of targets at a tolerance level, but these are
unidentifiable targets left out of the aggregate; the two failures there, ρ 0.97 / 0.99, are
not caused by the tolerance). Data that cannot exercise the loosening at all, because every
valid column lies within `maf_tol` of every other: yeast, SELEX background reads, the complete
combinatorial libraries (frequencies near 0.25 / 0.5), the avGFP and SARS-CoV-2 RBD DMS
libraries (every MAF ≤ 0.04), SARS-CoV-2 ORF8 (MAF span 0.031); 1000 Genomes AFR 300-SNP
segments use it for 3 % of targets.

*Why k = 3 is kept although the reason is not known.* The same loosening was
anti-conservative at k = 2 (above) and at k = 4 (1000 Genomes EUR, M7.10: z_rank +0.27).
There is no argument for why k = 3 should be safe; the exception stays because no null that
exercises it has failed anti-conservatively, and because without it k = 3 targets on short or
heavily filtered sequences keep few twins (shift-only: 0.6–3.1 of 8 on the Pfam nulls, 0.5–1.6
on MLST, 0.5–0.8 on HIVdb with more than half of the targets left with none). It rests on these calibrations only.

*What sets the direction of the shift.* Three measurements bear on it.
(a) M7.12 Task C (`validation/results/twins_maf_match.md`; the `twins_k3_exception.py`
designs, same targets and seeds; measured on the fold-switch phylogeny nulls before their
2026-12-19 rebuild and not re-run, so its phylogeny-null figures are not reproducible from an
empty cache): on the fold-switch phylogeny nulls the loosened twins are
more common than their targets (mean ΔMAF +0.009 to +0.046 per column, 53–72 % commoner), the
commoner twins' null g2 exceeds the target's slightly more often (0.50–0.58 of comparisons
against 0.47–0.52 for rarer ones), and z_rank falls (−0.13 to −0.24 at k = 2 and 3; 1miq,
whose g2 does not depend on the MAF, −0.00 to −0.02). On the 1000 Genomes, coalescent and
HGDP nulls the loosened twins are balanced or rarer and the shift is −0.10 to +0.02. Across
the 16 gated rows using the levels, Δz correlates with the share of loosened twins scoring
above their target (Spearman −0.52, p 0.04) more than with ΔMAF alone (−0.43, p 0.10); in
all 7 rows with |Δz| > 2 se a share above 0.5 goes with Δz < 0, but the per-twin effect is
small (0.504–0.541).
(b) `twins_external` (k = 2 tail, 20 testable gated designs): Δz falls with the signed MAF
difference of the loosened twins (Spearman −0.58, p 0.007): rarer twins on MLST (−0.009 to
−0.033 over all columns) and chrMT (−0.05 to −0.11) mostly go with upward shifts, slightly
commoner twins on Pfam (+0.007 to +0.025) mostly with downward or no shifts. The exceptions
are SH3_1 full and WW full (commoner twins, shift up: +0.099, +0.150) and MLST gdh (rarer
twins, shift down: −0.082). MLST and chrMT have rare-variant spectra, the Pfam domains
common-variant ones. At k = 3 the loosened twins' errors are nearly symmetric (−0.009 to
+0.008 except chrMT compact, −0.048 / −0.035) and Δz has no relation to them (Spearman
+0.06, p 0.82); the largest k = 3 upward shift is on the design with the most one-sided
difference (chrMT compact permutation).
(c) `twins_external_pathogen`: the signed differences are near zero (−0.005 to +0.009 at both
orders) and so are the shifts; the sign of the shift matches the sign of the difference in 14
of 27 rows (Spearman −0.15, p 0.47), which is what near-zero differences predict.

*Proposed reading, not established:* the sign of the shift is sign(ΔMAF of the loosened twins)
× sign(d null g2 / d MAF in that data). Under a phylogeny commoner columns carry more shared-
ancestry signal, so commoner twins score higher and the target ranks lower; where rarer
columns score higher (sparse tables), commoner twins would push the target up, and rarer twins
on a rare-variant spectrum where the null g2 rises with the MAF would do the same. The
direction is then a property of the dataset, not of k, which would explain why k = 3 looked
safe and k = 2 / k = 4 did not on the data where each was first measured. This reading fits
(a)–(c) but was not tested directly for HIVdb k = 2 or EUR k = 4.

*Not known:* why the loosened twins' frequency errors are much more one-sided for the k = 2
tail than for the k = 3 levels on the same data (MLST, chrMT); how much of each shift comes
from which targets get twins at all rather than from the twins' g2 (not separated); whether a
dataset exists on which the k = 3 levels fail anti-conservatively (the closest are the two
upward shifts above, z_rank +0.106 and +0.117 against the ±0.15 limit). Making the loosened
window symmetric about the target's MAF does not fix the direction: it overshoots on the
phylogeny nulls (3uyi k = 3 −0.17 → +0.19, M7.12 on the pre-rebase nulls) and halves the
twins found.

**k = 2 tolerance tail (opt-in).** `widen=hgsse.calibrate.WIDEN_K2_TOLERANCE_TAIL`
= `((2, 1), (4, 1), (16, 2), (16, 4))` follows the shift-only levels with two tolerance
levels (×2, ×4 of `maf_tol`). With half the columns invalid, the shift range alone leaves
k = 2 targets on L = 100–300 with 2.4–6.1 of 8 twins; the tail brings this to 7.5–8.0 and
looked calibrated on synthetic LD chains (above). M7.6d made it the k = 2 default on short
sequences; M7.6e made it opt-in again, because on real short-sequence data (HIVdb, 250
random pre-specified target sets per design, plan §20.4) it made the k = 2 aggregate
anti-conservative: z_rank mean +0.14 to +0.66 and 5 % rejection 4.4–18.0 %, 5 of 9 designs
above the binomial range (without it: mean −0.09 to +0.13, rejection 1.6–8.0 %, with 2.8–3.2
twins); the synthetic calibration did not show this. The later nulls (item 3 above) showed
the same upward bias on MLST and mitochondrial data and on the Pfam SH3_1 full null, and the
opposite on Pfam WW seed, MLST gdh and protein phylogeny nulls, so the tail's aggregate p can
be wrong in either direction. With the tail,
read the twins for lambda-style rescaling (pooled lambda, `log10_p_twin`), not for the
aggregate p. `params["n_widen_tol"]` counts the targets whose twins came from a tolerance
level; `widen_tol_available` and `widen_tol_scope` say whether and where a tolerance level
applies.

**Why the tolerance is not relaxed at k ≥ 4** (M7.10,
`validation/repro/repro_twins_k4_widen.py`): the targets that are short of twins are the
sparse ones (rare sites, whose 2^4 tables are mostly unidentifiable). Relaxing their
tolerance pairs them with twins on more common sites, and the null g2 of a sparse
identifiable 2^4 table is larger (synthetic: the mean χ²₁ CDF of g2 is 0.80 at minimum MAF
0.01 and 0.51 at 0.3), so these targets rank above their twins. On the real EUR k = 4 null
of `validation/twins.py` Q1 this gave z_rank mean +0.27 (300 sets; widening off −0.01,
the pool rounds, `exclude_targets` and `max_shift` without effect); shift-only widening gives
+0.11 with 7.8 twins found, and the k = 4 Q1 rows pass. The residual is the same mechanism
inside the absolute 0.1 tolerance: tighter matching (`maf_match="rel"`, `maf_tol=0.3`)
gives −0.00 on EUR and −0.12 on AFR but 6.9 twins instead of 7.8.

M7.12 looked for one frequency-match rule, the same at every k, that removes this offset
without the twin loss (`validation/repro/repro_twins_maf_match.py`,
`validation/results/twins_maf_match.md`; 28 rules screened on the EUR / AFR k = 4 rows, 12
run on every `twins.py` Q1 row, the 44 synthetic designs of `repro_twins_nearest.py` and the
30 null designs of `twins_k3_exception.py`). Gate: EUR k = 4 |z_rank mean| ≤ 0.05 with the
rejections in range, no gated row that passes under the default fails, at most 0.5 fewer
twins (of 8) on any gated row. **No rule passed.** Relative or scaled windows
(`|Δ| ≤ max(floor, r · MAF)`) fix EUR (−0.00 to −0.06) but either lose 0.6–1.0 twins (r ≤ 0.35)
or, being looser than 0.1 for common columns, give common targets rarer twins and break other
nulls (synthetic k = 2 chain +0.25, synthetic k = 4 MAF classes −0.23, coalescent windows
+0.26); MAF-ratio, rank-CDF, symmetric-window and tuple-product rules leave the offset or lose
twins. The closest is a rule that only narrows the window for rare columns,
`|Δ| ≤ min(0.1, max(0.07, 0.7 · MAF))` (different from the default only below MAF 0.14):
EUR k = 4 +0.003 (28 of 500 rejected, 7.72 twins), AFR −0.02, at most 0.46 twins lost on any
row; it also passes three designs where the default fails (the synthetic k = 4 chain and the
3uyi and 4cmq k = 3 phylogeny nulls). It
fails the gate on one row: a short synthetic k = 3 design has 3 of 200 rejections (range
4–16; default 4); on 1,000 further sets both pass (50 and 56 of 1,000). It is not a library
option: the gate was not met, and the owner decided (2026-12-18, plan §21.8) not to add it
even as a non-default option, so the residual k = 4 offset of about +0.1 under dense LD is a
known limitation. The rule and every number are in the script. The default is
unchanged.
`shortfall="drop"` keeps incomplete targets out of the aggregate, and `shortfall="raise"`
raises an error instead.

**Shortfall warning** (M7.12). Under both searches one `TwinShortfallWarning` per call is
emitted, and only when the outcome is short: at least 10 % of the targets have fewer than
`n_twins` twins, or a target has none (it is left out of the aggregate). The message gives
the share of short targets, the share with none, the median and 10 % quantile of twins per
target, the median eligible shifts and what can be changed (a larger `max_shift` or `widen=`
shift levels, `exclude_targets=False` for dense targets, fewer `n_twins`; loosening the
frequency match finds more twins but can bias the aggregate p). `params["twins_per_target"]`
holds the distribution of twins per target. Before M7.12 the staged search warned whenever
the median target had fewer than `2 × n_twins` eligible shifts, also when nearly every target
had all its twins (4,676 warnings in one HIVdb run, on designs with 7.5–8 of 8 twins); that
figure is still in `params["eligible_shifts"]`. Only the warning changed, no twin or score.

**Nearest-first search** (`search="nearest"`, opt-in, M10, plan §21). The rules above
(a `max_shift` default, widening levels that differ by k, a short-sequence `min_shift`
fallback) resolve one trade-off, matched twins against enough twins, three ways. With
`search="nearest"` the same rule holds at every k and sequence length: the match
(`maf_tol`, validity, exclusion, identifiability, `ld_match`) is never relaxed
automatically; each target's eligible shifts are taken in order of distance, from
`min_shift` outward to the sequence ends, until `n_twins` are found (left / right ties broken
by the seeded hash); there is no default `max_shift` and no automatic widening. The default
`min_shift` is span + 1, and a target with fewer than `n_twins` twins there is searched
again from 1 (overlapping shifts), keeping the search with more twins. That one fallback is
needed: without it, targets spanning more than half of a short sequence have no shift at all
(0 twins in every target of the span ≥ 60 % designs) and k = 2 targets on L = 100–300 with
half the columns invalid lose half their twins (1.2–3.2 against 2.4–6.1 of 8, 39–57 % of
targets with none). Fewer than `n_twins` twins is a normal outcome: targets keep what they
have, targets with none are left out of the aggregate, and one `TwinShortfallWarning` per
call summarises it; `params["twins_per_target"]` and `params["twin_distance"]` give the
distributions. Because nothing is relaxed, nearest finds fewer twins than the staged search
where the staged search loosens the frequency match (k = 3 on short sequences: 0.3–1.2 of 8
against 4.5–7.5; k = 3 under slowly decaying LD: 3.8–6.7 against 7.3–8.0), and the same
elsewhere. Synthetic gates (`validation/results/twins_nearest_synth.md`, 200 null target sets
per design, 44 designs): nearest passes (z_rank mean within ±0.15, 5 % rejection inside the
binomial range) wherever the staged search passes; both fail on the long k = 4 chain (z_rank
+0.21 nearest, +0.18 staged: the sparse-table bias below), on LD chains with ρ ≥ 0.9 at
k = 2 (both conservative, z_rank about −0.45 to −0.53) and at ρ = 0.99, k = 3 (17 of 200
rejections in both, range 4–16). Aggregate power on planted XORs at pre-specified targets is
within 6 % of the staged search's at k = 2–4. Known cost of nearness on dense real data:
the nearest shifts of a target with one-site blocks are its neighbours, which are often
perfect-LD proxies, so ties between target and twin scores are frequent (11 % of
comparisons at k = 2 on 1000 Genomes EUR cross tuples, 0.4 % with the staged search) and
make the rank test slightly conservative; and with no `max_shift` a search may run across
the boundary of concatenated chromosomes (set `max_shift` below the padding there).
On the real nulls of `validation/twins.py` Q1 (1000 Genomes EUR / AFR founders, yeast,
SELEX; `--search nearest`, `validation/results/twins_nearest.md`) all 20 gated z_rank rows
pass with nearest (staged, same code: 19). The k = 4 bias is larger on EUR founders (+0.16
against +0.11; AFR +0.07 against +0.05; one standard error is about 0.045), and the
secondary `z_perm` is too narrow on the six yeast rows (sd 0.78–0.85: with `max_shift` 30
the nearest markers of a segregant panel are near-copies of the target). Nearest therefore
stays opt-in (M10 progress log in the plan).

**Matching the LD inside the tuple** (`ld_match`, opt-in, M7.10). The site pairs inside a
shifted unit keep their lags under every shift, so the twin's LD can be compared pair by
pair with the target's: `ld_match="r2"` requires the mean pairwise r² within `ld_tol`
(default 0.05); `ld_match="margins"` requires every pair's minor-allele-oriented
correlation within `ld_tol` (default 0.1), which together with the per-site MAF match
matches the pairwise tables, i.e. the (k−1)-way margins of a k = 3 test. `ld_tol` is not
relaxed by widening. The result records `ld_target` and `ld_twin` (mean r²). It is a diagnostic, not a
fix: on neutral coalescent windows it cuts the survivors of twin rescaling (Scope paragraph)
but not to the expected ≈ 0, costs twins (`margins` at tolerance 0.2 leaves 37 % of k = 3
window hits short of 8 at the default `max_shift`, 14 % at 1000) and 2–4× the time
(`validation/results/twins_ld.md`). Pairwise LD does not determine the k = 3 term of a
haplotype block; its null depends on the local genealogy.

**Per target** the result reports:

- the twin scores and their mean, median and sd;
- the **contrast** (score − twin mean) and the **ratio** (score / twin mean);
- the **empirical rank** among the twins;
- `log10_p_f`, the target g2 divided by the twin-mean g2, tested against F(1, n). This is
  a local lambda smoothed over n twins. It is exact when target and twins are i.i.d.
  scaled χ²₁.

With n twins the smallest attainable empirical p-value is `1/(n+1)` (1/9 for n = 8), and
F(1, n) has a heavy tail. **Twins can never certify a single extreme hit.**

**Two uses. Keep them apart.**

1. **Aggregate test of a pre-specified target set.** Each target is compared with the mean
   of its own twins (a paired design), and the contrasts are summed over the set. A single
   1-vs-n comparison is noisy. The power comes from summing many of them. The variance of
   one contrast is `Var(target) + Var(twin)/n`, so going from 1 to 8 twins removes most of
   the background noise, with diminishing returns after that. `aggregate` reports three
   tests:
   - `z_rank` (**primary**; also `z`, `p`, `log10_p`): the sum of the targets' ranks
     among their twins, a generalised sign test. On real nulls it is calibrated in 19 of
     20 gated rows (`validation/results/twins.md`, Q1), and its gain from 1 to 8 twins is
     1.57–1.75× on real single-ancestry data (1.28× for the paired z on synthetic data).
   - `z_perm` (secondary): a randomisation test. Under exchangeability of target and twins
     within each set, the target label is uniform among the n+1 members. The z uses that
     label's exact conditional mean (0) and variance, and `p_perm_mc` is its Monte Carlo
     version. Calibrated in 13 of the 20 rows (it fails the k = 4 rows under LD).
   - `z_paired` (secondary): the mean contrast divided by its standard error. Calibrated
     in 11 of the 20 rows: right-skewed contrasts (a g2 target against the mean of a few
     g2 twins) bias it low.

   **This is valid only if the target set was chosen independently of the statistic on
   this data**, for example events defined by another tool or hits from a different
   cohort. A plain array of targets carries no provenance: with `selected=None` the
   p-values are reported with a `TwinTargetsWarning` saying that they assume pre-specified
   targets. Pass `selected=False` to declare that, or `selected=True` (or the `Hits`
   object) for hits of a scan of this data.
2. **Local calibration of individual scan hits.** The twins of all hits, pooled, form a
   matched empirical null: same geometry, same neighbourhoods, same per-column MAF.
   `pooled` gives its `lambda_median` and `lambda_q95`, and `rescaled_log10_p` rescales
   hit p-values by them, like the stratified local null. The two complement each other.
   The stratum null is estimated from millions of candidates but matched only coarsely,
   while the twins are matched to each hit but are few.

**Selection bias.** Scan hits were selected because they scored high in this data, so
they beat their twins by construction. On pure-null LD data the top 200 hits of a k = 3
scan give `z_paired` ≈ 70 against their twins, while the pooled twins stay near χ²₁
(λ_median within 0.7–1.4, `test_scan_hits_selection_bias_warned_and_exported`). When the
targets are a hit list (`Hits`, `HitArrays`, `ScanResult`, or `res.twins()` /
`hits.twins(ds)`), the function emits a `TwinSelectionWarning`, sets every aggregate
p-value to None and marks the aggregate as not valid. Use the twins of hits only for
lambda-style rescaling. The hits convenience adds the columns `lambda_twin`,
`log10_p_twin` (χ²₁ at g2/λ_q95 of the pooled twins) and `log10_p_twin_bonf`.

**Measured** (`tests/test_twins.py`):

- **Null calibration with the M7.6b defaults** (`tests/test_twins_defaults.py` and a
  100-replicate check; LD-only data, M = 600, L = 3000, 200 random targets): `p_rank` is
  uniform (KS p 0.19 / 0.86 / 0.08 at k = 2 / 3 / 4; 4 / 5 / 7 % rejections at 5 %), as
  with the pre-M7.6b settings (0.02 / 0.39 / 0.26; 4 / 6 / 6 %). Planted targets at
  < 10 % cover give the same z_rank (13.5 and 15.1) under the new and the old settings.
- **Null calibration.** On LD-only data (k = 3, M = 1000, 400 random targets, 8 twins)
  over 100 replicates (the test suite runs 30), `z_paired`, `z_perm` and `z_rank` have
  mean 0.02–0.17 and sd
  1.02–1.06, and they reject at one-sided 5 % in 5–7 % of replicates. With sparse cells
  (k = 4, M = 500, MAF 0.05–0.5) they have mean about −0.1, sd 0.92–0.99 and 2–5 %
  rejections. Target ranks among 8 twins are uniform on 0..8 (χ² p = 0.77 over 7 842
  targets).
- **Power from weak targets.** 5000 pre-specified triples each carry a planted 3-way term
  of about 3 samples per cell (M = 2000). None passes Bonferroni even over the 5000
  targets alone. The aggregate z by `n_twins`, mean of 2 replicates:

  | n_twins | 1 | 2 | 4 | 8 | 16 |
  |---|---|---|---|---|---|
  | aggregate z | 8.33 | 9.78 | 10.17 | 10.66 | 10.77 |
  | sd of the contrast | 2.24 | 1.99 | 1.87 | 1.81 | 1.78 |

  The gain is larger when the background variance dominates the target's (weaker
  signals, noisier regions). The upper limit, for a pure-noise target, is
  √(2 / (1 + 1/8)) ≈ 1.33× from 1 to 8 twins.
- **Regional inflation.** One half of the loci is LD-only and the other half a
  2-population mixture (Fst 0.2). For random k = 3 targets, the global `lambda_gc` (1.2)
  gives 3–3.5 % rejections at nominal 5 % in the clean half and 10–12 % in the mixture
  half. The per-target twin F-test gives 4.7–6.7 % and 6.2–7.4 %. Inflation within a
  mixture region differs from tuple to tuple, so the F reference is approximate there,
  but the twins' empirical rank stays calibrated.

**Tuning.**

- `n_twins`. The default 8 removes all but 1/8 of the background variance. Beyond 8 the
  gain is small, unless the background variance is large compared with the target's.
- `max_shift`. This is the "regional" radius: the distance over which you believe
  background effects (LD, frequency spectrum, data quality, local structure) are shared.
  The default is `max(200, 2 × span)` loci, capped at L − 1. Larger values give more
  eligible twins and less locality.
- `min_shift` and `exclusion`. The defaults only prevent overlap. Twins within the LD
  range of their target are correlated with it. The correlation shrinks the variance of
  the contrast, but the target is then compared against a partial copy of itself. For
  approximately independent twins, set `min_shift` or `exclusion` beyond the LD decay
  length (`hgsse.tuner.ld_decay(ds)["decay_length"]`).
- `maf_tol` and `maf_match`. All k columns must match at once, so the eligible fraction of
  shifts is roughly p^k, where p is the per-column match probability. The default absolute
  tolerance of 0.1 finds 7–8 twins for k = 3 and about 6.8 for k = 4 on a uniform MAF
  spectrum. Use `maf_match="rel"` for spectra dominated by rare variants; the default
  `widen="auto"` fills shortfalls by widening the shift range. At k ≥ 4 do not relax the
  tolerance to fill them (`widen=True`): it biases the aggregate test (see above). Inspect
  `shortfall`, `widen_level` and `n_eligible`.
- `exclude_targets`. This is restrictive for dense target sets: 50 000 targets × 4 loci in
  200 000 loci leave few eligible shifts. The default `"auto"` turns it off when targets
  cover 10 % of the valid loci or more.

**Limits.** Twins match geometry, neighbourhood and marginal frequencies, not the LD
pattern inside the tuple (pairwise LD only with `ld_match`, which is not enough). A target in an unusual haplotype block can still differ from
its twins for reasons unrelated to an interaction. Exchangeability of target and twins is
an assumption, approximately met for targets placed independently of the data. The
aggregate tests treat target sets as independent. Overlapping targets, or targets sharing
twins, make them anti-conservative.

**With sample strata** (`twin_background(..., strata=labels)`; `res.twins()` and
`hits.twins(ds)` inherit the scan's strata). Twins correct regional site effects; strata
correct sample structure. The two compose: targets and twins are scored with the stratified
statistic, exactly as a stratified scan annotates its hits (`g2` = `g2_common`, or for
`strata_score="sum"` the χ²₁ value with the same p-value as `g2_sum`, so the pooled λ stays
on the χ²₁ scale), and a tuple with no informative stratum is unidentifiable. Unstratified
twins of a stratified scan's hits would measure the pooled statistic's inflation, which the
stratified p-values no longer have. On a 2-population mixture (Fst 0.15, k = 2) the pooled
twin λ_q95 of random targets is above 3 without strata and 0.8–1.25 with the true labels
(`tests/test_twins_strata.py`). Twins never substitute for strata: structure inflates every
tuple of differentiated sites, wherever it is, so a local background matched by position
and MAF inherits it and rescaling by it restores only the bulk.

On a complete-case dataset (`missing="complete_case"`) twins with strata are scored like
the scan's hits: each tuple over its complete samples, the strata restricted to those
samples (`complete_case.annotate_strata`, `min_stratum_size` applied per tuple), so a twin
whose complete set leaves no informative stratum is unidentifiable. `min_complete` is not
supported there (ValueError).

## Sample strata (`strata=`)

`hgsse.scan(ds, topology, strata=labels)` (opt-in, metric `g2`, CPU for now) tests each
candidate's k-way interaction **conditional on a sample stratum**: batch, plate,
population, or a cluster derived from the data. All lower-order terms are free within each
stratum, so allele frequencies and pairwise (up to (k−1)-way) associations may differ
arbitrarily between strata; only the k-way term is tested. The executable definitions,
including every edge case, are in `hgsse.reference.g2_stratified`.

**Statistics.** For stratum h the tables with the same (k−1)-way margins are
`c^h − δ_h s` (as in the unstratified test). Let `f_h(δ) = Σ_x s_x ln(c^h_x − δ s_x)`.

- `g2_sum = Σ_h G²_h`: each stratum's own §4.2 statistic, summed; χ² with df = number of
  informative strata. Sensitive to a k-way term in any stratum, of any sign.
- `g2_common` (default score): one k-way contrast θ shared by all strata, nuisance terms free
  per stratum (the k-way analogue of Cochran–Mantel–Haenszel; at k = 2 it is the LRT of the
  common log odds ratio). Each stratum's fit at θ solves `f_h(δ_h) = θ`; the MLE θ̂ solves
  `Σ_h δ_h(θ) = 0`. χ²₁. Reported `theta` is θ̂ (natural-log k-way contrast;
  `Σ_x s_x ln m_x`), `z = sign(θ̂)·√g2_common`.
- `g2_het = g2_sum − g2_common`: heterogeneity of the k-way term between strata, df =
  informative strata − 1. A large `g2_het` with a small `g2_common` means strata disagree
  (opposite signs, or an effect in one stratum only).
- Exact conditional p (`log10_p_exact`): conditional on every stratum's (k−1)-margins the
  statistic `T = Σ_h u_h` has the convolution of the per-stratum §4.5 distributions;
  two-sided, as §4.5. Computed for hits only.

**Edge cases.** A stratum is *informative* if it has at least `min_stratum_size` samples
(default 20) and an identifiable table; others contribute nothing (to statistics, df or the
exact p). A table with zero cells in only one sign class is informative. If no stratum is
informative the candidate scores 0 and is counted in `n_unidentifiable`. With a single
informative stratum every statistic equals the unstratified one exactly. When every
informative stratum is separated in the same direction (each has a zero cell of the same
sign class) there is no finite θ̂: `Σ_h δ_h(θ)` keeps one sign for all θ. The statistic
then takes its finite limit (`theta = ±inf`, `g2_het = 0`, `g2_common = g2_sum`), which
matches iterative proportional fitting. `min_stratum_size` exists because with many tiny
strata the unconditional MLE of a common effect is biased (Neyman–Scott); the exact p is
conditional and unaffected.

**Ranking.** `strata_score="common"` ranks by `g2_common` (1 df for every candidate, so
comparable). `"sum"` ranks by `−log10 p` of `g2_sum ~ χ²_{n_informative}`, because df vary
between candidates.

**Validation (synthetic 2-population mixtures, M = 1000, L = 300, MAF 0.05–0.5, windows
W = 20 / 10 at k = 2 / 3, true population labels as strata, 200 datasets per cell, ranges
over three seeds for k = 3, Fst = 0.1; fraction of datasets with any Bonferroni-significant
hit):**

| k | Fst | no strata | site-side local null | strata: common χ²₁ | common exact | sum |
|---|---|---|---|---|---|---|
| 2 | 0.1 | 100 % | 88 % | 5.0 % | 4.5 % | 6.0 % |
| 2 | 0.2 | 100 % | 86 % | 5.5 % | 5.0 % | 8.0 % |
| 3 | 0.1 | 10.5–20 % | 8–13 % | 5.5–10.5 % | 2–3 % | 5.5–7.5 % |
| 3 | 0.2 | 99 % | 87 % | 7.5 % | 2.0 % | 5.0 % |

`lambda_gc` with the true labels as strata: 1.005–1.008 at k = 2 (2.5–6.5 without) and
1.06–1.09 at k = 3 (1.07–1.22 without). Without structure the same k = 3 scans give 5–7 %
(χ²₁) and ≈ 1.04–1.05 for λ: the k = 3 residue of the χ²₁ p-value with strata is a
sparse-cell effect (each stratum has half the samples), not leftover structure. Prefer
the exact p with strata at k ≥ 3 and low MAF.

**Power.** Strata split every table. With strata that are unrelated to the data
(`bench/power_strata.py`, planted XOR, M = 2000, Bonferroni over 10⁶ tests), the common
rule loses almost nothing at k = 2–4 for up to 8 strata (iid: mean detection z within
0.05 of the unstratified), loses a little at k = 5 with 8 strata on iid data (z 5.98 → 5.90), and
loses heavily at k = 5 on LD data with 8 strata (z 2.86 → 1.52), where per-stratum tables
become sparse or separated. The sum rule pays for its extra degrees of freedom when the
effect is shared (k = 4, 8 strata: power 0.53 → 0.06) but is far more powerful when the
effect sits in one stratum (k = 4, 8 strata, same number of altered samples: 0.00 → 0.72;
common 0.01). Compute grows with the number of strata (per-stratum reductions and a nested
solve per candidate): about 5–8× slower with 2 strata and 25–36× with 8 on the CPU when
every candidate is fully scored (histogram on, k = 3–4), less in top-K mode where exact
bounds skip most candidates.

**When to stratify, and when it does not help.**

- In unstructured data stratification is pure loss (power and time).
- Never stratify on anything downstream of the interaction (a phenotype that the
  interacting sites influence, or a variable selected on it). Conditioning on a
  consequence can create or hide k-way terms.
- Strata remove structure that is *between* strata. Structure within strata (continuous
  ancestry gradients, admixture, sub-clusters) remains; check `lambda_gc` by order with and
  without strata. Coarse principal-component bins capture only part of a continuous gradient.
- Clade strata (alignments clustered by identity) only partly address phylogeny: shared
  ancestry inside each clade still makes sites co-vary.
- Duplicates and close relatives need deduplication, not strata: a stratum of
  near-identical samples still contributes their shared combinations, and families are far
  smaller than `min_stratum_size` (see [Related samples](#related-samples-and-phylogeny)).
- Selection on a phenotype (case-only or extreme sampling) is not a confounder in this
  sense; strata do not undo it.
- In the synthetic mixtures above structure inflation is mainly a k = 2 (and k = 3)
  effect. Real pooled ancestries are not: on 1000 Genomes (10,000 SNVs of chr21 + chr22,
  tuples across the two chromosomes, 2,590 founders of 26 populations) unstratified λ_q95 is 21.3, 6.0, 2.1, 1.6 at
  k = 2, 3, 4, 5 with ≥ 20,000 Bonferroni hits at k = 2–4.

**Real data (`validation/results/human_strata.md`).** Stratify at **every** order for pooled
ancestries; strata are not the remedy for relatedness or for LD.

- Pooled ancestries: super-population strata bring λ_q95 to the single-ancestry level
  (founders: 1.08, 1.04, 1.15, 1.42 at k = 2–5, against 1.00–1.04, 0.99–1.01, 1.02–1.07,
  1.36–1.39 for EUR / AFR founders) and leave at most 1 Bonferroni hit per order; on the
  1,372-sample pooled set of the plan, 1,273,192 → 0 hits at k = 2 and 459,991 → 0 at k = 3.
- Relatedness: with the 612 offspring included, λ_q95 stays at 1.20–1.50 with strata (and
  1.12–1.27 at k = 2–4 within EUR or AFR alone); drop offspring or keep one sample per
  family.
- LD: within-window haplotype terms remain after stratification (≥ 20,000 Bonferroni hits
  at k = 2–3 with any labeling; they appear in single-ancestry founders too).
- Labels vs PCs: k-means clusters on 8 PCs of LD-pruned columns (5 or 12 clusters) match
  the labels; crossed quantile bins of PC1–PC2 leave most of the inflation (λ_q95 1.70 at
  k = 2, thousands of hits). Prefer the coarsest labels that reach the single-ancestry
  level: 26 populations gain little at k = 2 and cost testable candidates at k ≥ 4, where
  the χ²₁ reference becomes anti-conservative (5 % rate 14.8 % asymptotic vs 1.7 % exact at
  k = 4); read the exact p with many strata.

### LD decay within strata (allocator split gap, M8b)

A far split (`Topology.split`, blocks more than `gap_min` loci apart) is a near-null design
only when `gap_min` exceeds the distance over which sites are still associated. Pooled over
ancestries, `hgsse.tuner.ld_decay` measures between-stratum allele-frequency differences as
LD at every distance (the pooled 1000 Genomes founders reach the 2,000-locus cap), but the
common-effect statistic only compares samples within a stratum, so what matters for a
stratified scan is the LD *within* strata. `hgsse.tuner.ld_decay_within_strata` computes r²
for the same anchor pairs within each counted stratum s (the stratum's own haplotype and
allele frequencies; pairs monomorphic in s are skipped; background 1/M_s) and combines the
strata with weight M_s per informative pair: the curve Σ_s M_s Σ r²_s / Σ_s M_s n_s against
the background Σ_s n_s / Σ_s M_s n_s, with the same detection rule as `ld_decay`. Why size
weights: the common-effect score of a site pair sums the per-stratum contributions,
O_s − E_s ≈ M_s D_s, over a variance Σ_s M_s p_s q_s, so an association present only in
stratum s reaches the stratified test with noncentrality ≈ M w_s² r²_s (w_s = M_s / M): it
is diluted by w_s² relative to testing s alone. The size-weighted curve dilutes the same
association only by w_s, so (like `ld_decay`, a statement about the mean r² of the pairs
at a lag, not about the most associated pair) it is a conservative proxy for the residual
association the stratified test sees; the largest per-stratum decay
(`max_stratum_decay`, also reported) is more conservative still, but it is set by each
stratum's own detection power (1/M_s background) rather than by what the pooled stratified
test sees. With strata the allocator uses the size-weighted length for the far-split
`gap_min` (`split_gap="auto"`; `"pooled"` restores the pooled length). Validation:
`validation/results/allocator_cost.md` (gate 4) and `allocator.md`. On the 1000 Genomes
founders with super-population strata the within-strata length is still the 2,000-locus cap:
the admixed AMR stratum carries admixture LD at every distance (AFR 1,409, EUR 785, SAS 883,
EAS 553 loci; size-weighted 2,000), so the gap does not change; without AMR it falls to
1,409 loci. On a synthetic design with LD blocks of 5 and 60 loci in two strata it falls from
the cap to 68 loci, with no far-split false positives at either gap.

### Deriving strata (`hgsse.strata`)

The engine takes any label per sample; the helpers derive labels and decide what happens to
cells smaller than `min_stratum_size` (which the engine skips):

- **Labels** (`strata_from_labels`): batch, plate, population, or several columns crossed
  (super-population × population, population × batch). Small cells fall back to their
  parent's remainder (`EUR|*`), then to one global remainder. A remainder is a pooled set,
  not a group: structure between the merged cells stays inside it. **With many small
  groups, pass hierarchical labels** (`{"region": ..., "population": ...}`, coarse to
  fine): small populations then pool within their region. Flat population labels pool the
  small populations of every continent into one global remainder `"*"`; on HGDP that took
  tail inflation back to 3.66 (1.13 with region strata). On a synthetic two-level
  hierarchy (4 regions at Fst 0.15, each with 2 populations of 150 and 10 of 12; k = 2)
  λ_q95 is 8.8 unstratified, 1.82 with flat population labels (a 29 % global remainder)
  and 1.00 with `{"region", "population"}` (`tests/test_strata_helpers.py`). A
  `StrataWarning` is emitted when a merged remainder of several cells holds more than
  10 % of the samples or is the largest stratum, and when single-column labels produce a
  global remainder. With genotypes, `remainder_heterogeneity` (run by
  `scan(..., strata=LabelStrata)` and `structure_report`) estimates the 1-site frequency
  differentiation (Fst-like, sampling-corrected) between a remainder's member cells and
  warns when it reaches half of the differentiation between the strata themselves (flat
  case above: 0.117 against 0.090; hierarchical remainders 0.007–0.009 against 0.123).
  `small="merge"` stays the default: dropping the small groups (`"drop"`) or leaving them
  uncounted (`"keep"`) loses their samples.
- **Principal components** (`principal_components`, `strata_from_pcs`): a randomised SVD of
  the standardised binary matrix on a column subset (LD-pruned for haplotype data;
  otherwise PCs describe haplotype blocks), then quantile bins per PC (crossed) or k-means
  clusters. Bins cut a continuous gradient into steps: b quantile bins of a uniform
  gradient leave about 1/b² of its variance inside the bins (75 % captured with 2 bins,
  89 % with 3; `report["pc_variance_captured"]`). k-means on several PCs follows discrete
  clusters (continents) much better than crossed bins of two PCs.
- **Clades** (`strata_from_clades`): identity clusters of an alignment at a threshold, or
  at a threshold searched for a target number of clades, or an external tree cut.

The cost of finer strata is power and time: every stratum splits the 2^k table, so at
k ≥ 4 many per-stratum tables are unidentifiable (`n_informative` drops, the testable
fraction falls) and the χ²₁ reference of `g2_common` becomes anti-conservative over many
sparse strata (use the exact p); compute grows roughly with the number of counted strata.

### Diagnostics (`structure_report`)

`hgsse.calibrate.structure_report(ds, topology, ks, strata={...})` puts the numbers needed
to choose a treatment side by side: per order k and labeling, λ_gc and λ_q95 (with
censoring flags), the testable fraction, 5 % / 1 % / 0.1 % rejection rates on random
candidates and the Bonferroni count, next to the pooled-twin λ of random targets. Run it on
a null design (sites beyond LD, e.g. different chromosomes). Its recommendation is a stated
heuristic (none / dedup / strata / twins); read the findings it prints.

It also checks for related samples (`relatedness_check`, on by default), since relatedness
calls for de-duplication or one sample per family rather than strata. With
`groups=` (family / pedigree labels) it counts samples in groups of size ≥ 2 and flags
≥ 1 %. Without labels it computes pairwise identity-by-state on a subsample
(`relatedness_samples` = 600 samples, `relatedness_markers` = 3,000 loci) and flags an
excess of high-identity pairs: pairs above median + 6 robust SD of the pair distribution,
when there are ≥ 3 of them and more than 10× what a normal tail would give. With
`expected_freq=` (e.g. 0.5 for a cross) it also flags allele-frequency dispersion outside
0.7–1.5× the binomial expectation. A flag turns the recommendation into "de-duplicate /
keep one sample per family" (`hgsse.samples.one_per_group`). It is a screen: IBS misses
relatives whose identity overlaps the unrelated distribution (see
[Related samples](#related-samples-and-phylogeny)).

## Group contrast (`contrast=`)

`hgsse.scan(ds, topology, contrast=labels)` (opt-in, metric `g2`, CPU and GPU) asks whether
a k-way term **differs between groups of samples**: selected against reference library,
cases against controls, condition A against B. The scan space is unchanged (the same
candidates); only the score changes. The executable definitions, including every edge
case, are in `hgsse.reference.g2_contrast`, `hgsse.reference.exact_log10_p_contrast` and
`hgsse.reference.exact_log10_p_contrast_cells`;
`hgsse.reference.g2_contrast_loglinear` re-derives the statistic by IRLS on the full
log-linear model (agreement ≈ 10⁻⁹).

**Statistic.** Each group g (and, with `strata=`, each group × stratum *cell*) has its own
2^k table. Every lower-order term (all site subsets of size < k) is free in every cell.

- null: one k-way term θ shared by all groups (and strata);
- alternative: one θ_g per group, shared across the strata of that group.

`g2_contrast` is the likelihood-ratio statistic, χ² with df = (informative groups − 1); 1 df
for two groups. In terms of the stratified statistics of the previous section, computed
with the cells as strata,

    g2_contrast = Σ_g g2_common(cells of group g) − g2_common(all cells)
                = g2_het(all cells) − Σ_g g2_het(cells of group g),

and without strata (one cell per group) it is exactly `g2_het` with the groups as strata.
The engine evaluates the second form, which avoids the cancellation of the first. A group
is *informative* if at least one of its cells is (as in the previous section: at least
`min_stratum_size` samples and an identifiable table); a candidate with fewer than two
informative groups is untestable (g2 = 0, counted in `n_unidentifiable`). Separation
follows the stratified conventions: θ_g = ±∞ when every informative cell of a group is
separated in the same direction; the statistic stays finite.

For two groups the signed quantities use a reference group (the first label in sorted
order, or `reference=`): `theta_diff = θ̂_other − θ̂_reference` and
`z_contrast = sign(theta_diff) · √g2_contrast`. Per group, `theta_<g>` and `g2_<g>` are the
within-group 1-df common-effect fit and test, so a hit can be read as "present in selected
(`g2_sel` large), absent in reference (`g2_ref` ≈ 0)".

**What a contrast hit means, and its direction (M9b).** The contrast tests whether the
k-way term **differs** between groups. It does not remove structure that is present in a
reference group: a reference term that the other group amplifies, weakens or reverses is a
legitimate contrast hit. On real data this is most of the reference structure. Of 1,317
pairwise Bonferroni hits of the unselected SELEX background libraries, 35 % are no longer
hits in the selected-against-background contrast, 13 % are contrast hits carried by the
background and 51 % contrast hits carried by the selected library; on GB1, 13 of 207
(6.3 %) pairwise hits of the input library alone are contrast hits carried by the input
(plan §20.1). Reading a hit therefore needs its direction, given per hit in `carried_by`
from the within-group signed tests `z_g = sign(θ̂_g) · √g2_g`:

- `"neither"`: no group is nominally significant alone (every |z_g| < 2): the groups
  differ, but neither term is clear by itself;
- `"reversed"` (two groups): both groups are nominally significant (|z_g| ≥ 2) with
  opposite signs;
- otherwise the name of the group with the larger within-group `g2_g` (the two terms have
  the same sign, or one is ~0): a term present in that group and absent, weaker or of the
  same sign but smaller in the other.

With more than two groups `carried_by` is the group with the largest `g2_g` (or
`"neither"`); it is descriptive only and does not say which pairs of groups differ.
`Hits.is_carried_by(group)` gives the boolean mask (also `"reversed"` / `"neither"`), e.g.
to keep the hits carried by the selected library or to clump them; the counts are in
`Hits.meta["contrast"]["carried_by_counts"]`. The threshold 2 is a reading aid, not a
test: the within-group tests are not corrected for multiple testing.

**Exact p (two groups, no strata).** Condition on each group's (k−1)-margins and on the sum
of the two k-way deviations. With the §4.5 parametrisation of group g's tables
`c^g − u_g s`, the conditioning fixes `u_0 + u_1 = 0`, so the conditional distribution is
one-dimensional in `u = u_0`:

    P(u) ∝ w_0(u) · w_1(−u),    w_g(u) = Π_x 1 / (c^g_x − u s_x)!

over the u for which both tables are non-negative (Zelen's test of a common odds ratio,
generalised to k-way terms). This is free of every nuisance parameter under the null of
equal θ. Two-sided p = Σ P(u) over P(u) ≤ P(0)·(1 + 10⁻⁷) (the same ordering and
tolerance as §4.5 and the stratified exact p). If either group's table is not informative,
`log10_p_exact` = 0.

**Exact p, every design (M9c: two groups within strata, more than two groups, with or
without strata).** Index the informative cells by i (group g(i); a group's cells are its
strata). Conditional on cell i's (k−1)-way margins its table is `c^i − u_i s` with

    P(u_i | margins) ∝ w_i(u_i) · λ_{g(i)}^{u_i},    w_i(u) = Π_x 1 / (c^i_x − u s_x)!,

where λ_g is a function of θ_g alone (the k-way term enters the table only through
`Σ_x s_x · table_x = Σ_x s_x c^i_x − 2^k u_i`). Under the null (one θ for all groups) every
λ is equal, so `U = Σ_i u_i` is sufficient for it, and given U = 0 (the observed value) the
cells' shifts have the joint law `Π_i w_i(u_i)` on `Σ_i u_i = 0`, free of every parameter.
Under the alternative the group totals `V_g = Σ_{i∈g} u_i` are the sufficient statistics of
the θ_g, so the test uses V with

    P(V) ∝ Π_g W_g(V_g)   on   Σ_g V_g = 0,    W_g = the convolution of the w_i of group g,

observed point V = 0, and the two-sided p = Σ P(V) over P(V) ≤ P(0)·(1 + 10⁻⁷) (the same
ordering and tolerance as above). Within a group, how V_g splits over the strata carries no
information on the θ_g (its conditional law given V_g is free of them), so it is summed out.
Two groups give a one-dimensional distribution (`P(v) ∝ W_0(v) W_1(−v)`; without strata
exactly the two-group test above); G groups a (G − 1)-dimensional lattice. Groups without
an informative cell drop out, as for df; fewer than two informative groups give
`log10_p_exact` = 0 (p = 1).

Computation (`hgsse._core.exact_log10_p_contrast`). Each cell's log-concave weight is kept
where it is within T = D + Λ + ln S + 40 of its maximum (D = Σ_i [max ln w_i − ln w_i(0)],
Λ = Σ_i ln(support size of cell i), S cells), groups are log-space convolutions of their
cells. The denominator Σ P(V) is the full convolution of the group weights evaluated at
Σ V = 0; the numerator walks V in shells of decreasing probability around the mode, with
the last two groups handled as a log-concave slice (binary search for the interval above
the threshold, then flank walks), and prunes partial sums whose bound is below
ln P(0) − Λ_G − 40 (Λ_G = Σ_g ln(group support size)). Both truncations drop less than
e⁻⁴⁰·P(0) in all, and the numerator is at least P(0), so the relative error of p is below
10⁻¹⁵ plus rounding. The work (weights evaluated, convolution products, enumerated points)
is capped per hit at `hgsse.contrast.EXACT_MAX_POINTS` (2·10⁷, at most about 0.2 s): beyond it
`log10_p_exact` is NaN and `exact_capped` is True, and the asymptotic χ²_df p
(`log10_p`) is the one to use. The cap is reached only with large dense tables, where the
asymptotic p is accurate: at M = 50,000 and k = 2–4 with three or more groups or with strata
(below).

**Multiple testing.** `log10_p_bonf` / `log10_p_exact_bonf` use `n_evaluated`;
`log10_p_exact_testable_bonf` uses `n_testable`, the candidates informative in at least
two groups. Two groups rank by a 1-df statistic, so BH over the retained prefix is exact as
for the plain scan. With more than two groups df vary between candidates (an untestable
group lowers df), ranking is by `g2_contrast` and the BH values are upper bounds;
`max_log10_p_bonf` converts with χ²₁, which is conservative for G > 2.

**Groups and strata.** Groups smaller than `min_group_size` (default 20) are an error, not
a merge: pool or drop them explicitly. With `strata=`, a stratum takes part only if every
group has at least `min_stratum_size` samples in it; strata that lack a group cannot inform
the contrast, are left out (a `UserWarning` names them) and are reported in
`Hits.meta["contrast"]["strata_skipped"]` (with `n_samples_skipped`). Without strata each group is one cell, whose
minimum size is `min_group_size`.

**Limits.**

- Power is bounded by the sparser group, usually the reference: the contrast pays for the
  sampling noise of both θ̂_g, so it is less powerful than the within-group test of the
  selected group alone when the reference truly has θ = 0.
- A tuple is untestable when a group's table is unidentifiable (a zero cell on both sides
  of the sign split, in every cell of the group). With two groups that removes the tuple;
  with more it lowers df.
- θ is on the log-linear scale. A difference in θ is a difference in the k-way term;
  equal θ with very different margins (allele frequencies, pairwise LD) is "no contrast"
  by construction. At k = 2 the k-way term is the pairwise term, so different LD between
  groups *is* a k = 2 contrast.
- With strata the model assumes θ_g is shared across the strata of a group (the common
  effect within the group); differences in θ between strata of one group are not modelled.
- `complete_case`: each cell's table is over its own samples present at all k loci
  (CPU only). Missingness that differs between groups changes each group's sample; this is
  valid for the contrast unless missingness within a group depends jointly on all k
  residues.
- Sparse cells: as for the plain g2 (§ Sparse cells), the χ²_df reference is
  anti-conservative when the cells are sparse (measured below: up to 27 % rejections at the
  5 % level); the exact p is not.

**Validation (synthetic; `tests/test_contrast.py`, `bench/bench_contrast.py`).**

- Calibration with a shared k-way term (both groups θ = 0, 3, 4 or 6 at k = 2, 3, 4,
  group sizes 5,000 vs 500, different margins and pairwise terms per group, 600 replicates
  per setting): λ_q95 0.88–1.17, 5 % rejection 3.9–6.9 % (asymptotic) and 2.0–5.3 %
  (exact). At k = 4 with sparse cells (per-site logits N(0, 0.8)) the median λ is 1.15–1.38
  (sparse-cell inflation of the median, λ_q95 ≤ 1.17); with dense cells the asymptotic p is
  uniform (KS) at every k.
- Groups that differ only in lower-order structure (margins shifted by 1 logit, strong
  pairwise terms, or Markov chains with LD ρ = 0.7 vs 0.1): no Bonferroni contrast hit at
  k = 3, 4 and λ_q95 < 1.3; at k = 2 the LD difference is found, as it should be.
- Group membership confounded with population (80 / 20 vs 20 / 80, Fst 0.25): the
  unstratified contrast is inflated (k = 2 λ_q95 > 1.5); the contrast within population
  strata is calibrated (λ_q95 < 1.25, no Bonferroni hits).
- Power: a 3-way term in one group only is the top hit (`theta_sel` > 1.5, `g2_ref` ≈ 0);
  the within-group scan of the selected group alone is more powerful, as expected.
- Direction (`tests/test_contrast_direction.py`, k = 2 and 3): a term only in group A is a
  contrast hit carried by A, only in B carried by B, in both with equal strength no hit,
  in both with opposite signs a hit marked `"reversed"`.
- Exact p, every design (M9c, `tests/test_contrast_exact.py`): the engine agrees with the
  reference (full supports) and with a brute force over every cell's shift to 10⁻⁹ in
  log10 p on 48 small tables (two groups × 2–3 strata, three and four groups, three
  groups × 2 strata, left-out and unidentifiable cells), with the reference on moderate
  tables, and with Monte Carlo draws of the conditional null (independent cell shifts kept
  when they sum to 0) within 4.5 SE. Null calibration on sparse tables (independent
  Poisson cells sharing one k-way term, main effects and at k ≥ 3 pairwise terms free per
  cell, 2,000 replicates per row, mean count 2 or 6 per table cell; testable replicates
  only): rejection at 5 % with the exact p is 0.0–5.0 % (never above nominal) where the
  asymptotic χ²_df p rejects 5.6–27.8 %:

  | design | k | mean count | exact 5 % | asymptotic 5 % | exact 1 % | asymptotic 1 % |
  |---|---:|---:|---:|---:|---:|---:|
  | 2 groups × 4 strata | 2 | 2 / 6 | 1.7 / 3.4 % | 9.0 / 5.6 % | 0.3 / 0.9 % | 2.5 / 1.4 % |
  | 2 groups × 4 strata | 3 | 2 / 6 | 0.6 / 2.1 % | 16.5 / 6.9 % | 0.0 / 0.4 % | 4.8 / 1.7 % |
  | 2 groups × 4 strata | 4 | 2 / 6 | 0.9 / 1.8 % | 27.4 / 13.3 % | 0.5 / 0.3 % | 11.4 / 3.8 % |
  | 3 groups | 2 | 2 / 6 | 1.3 / 3.5 % | 10.5 / 7.9 % | 0.2 / 0.4 % | 1.9 / 1.4 % |
  | 3 groups | 3 | 2 / 6 | 0.8 / 2.4 % | 16.9 / 9.5 % | 0.0 / 0.3 % | 4.4 / 2.2 % |
  | 3 groups | 4 | 2 / 6 | 0.0 / 1.0 % | 23.6 / 14.8 % | 0.0 / 0.1 % | 16.4 / 3.6 % |
  | 4 groups | 2 | 2 / 6 | 2.6 / 4.9 % | 10.6 / 8.1 % | 0.3 / 0.8 % | 2.0 / 1.8 % |
  | 4 groups | 3 | 2 / 6 | 1.4 / 3.2 % | 16.2 / 9.5 % | 0.2 / 0.5 % | 4.4 / 2.0 % |
  | 4 groups | 4 | 2 / 6 | 0.9 / 1.8 % | 27.8 / 14.8 % | 0.0 / 0.2 % | 8.7 / 4.2 % |
  | 3 groups × 2 strata | 2 | 2 / 6 | 3.7 / 5.0 % | 11.6 / 6.8 % | 0.4 / 0.9 % | 3.1 / 1.4 % |
  | 3 groups × 2 strata | 3 | 2 / 6 | 1.1 / 3.4 % | 20.6 / 8.2 % | 0.1 / 0.7 % | 5.9 / 1.9 % |
  | 3 groups × 2 strata | 4 | 2 / 6 | 0.0 / 2.2 % | 25.7 / 15.3 % | 0.0 / 0.3 % | 12.0 / 4.1 % |

  (At mean count 2 and k = 4 only 55–219 of 2,000 replicates are testable.) Cost per hit
  (one core, loaded machine, median of 7 tables; null / a hit with θ differing by 1.5
  between groups; a capped hit stops at the cap): below 1 ms for every design at M = 500
  and for k ≥ 4 at M = 5,000; at M = 5,000 and k = 2 four groups 22 / 57 ms, the other
  designs ≤ 12 ms. At M = 50,000: two groups × 4 strata 47 / 131 ms (k = 2, capped in 7 of
  14), 12 / 109 ms (k = 3, 6 of 14), 3 / 35 ms (k = 4), ≤ 6 ms (k ≥ 5); three groups
  14 / 1 ms (k = 2, 7 of 14 capped), 2 / 130 ms (k = 3), ≤ 19 ms (k ≥ 4); three groups × 2
  strata 20 / 113 ms (k = 2, 7 of 14), 9 / 80 ms (k = 3, 6 of 14), ≤ 17 ms (k ≥ 4); four
  groups 154 / 135 ms (k = 2, all capped), 49 / 121 ms (k = 3, 7 of 14), 5 / 60 ms (k = 4,
  6 of 14), ≤ 7 ms (k ≥ 5). A capped table costs 110–190 ms. Two groups without strata
  (unchanged): ≤ 0.7 ms.

## Two-stage correction (`hgsse.rescore`)

Discrete strata cannot express a continuous covariate (an admixture cline, a PC gradient),
sample weights, kinship or a phylogeny, and the engine only counts. The two-stage hook
scans fast, keeps a generous list of survivors (e.g. every candidate with Bonferroni
`log10 p ≤ 0`), and rescores them with a user model. Declaring hits on the rescored
p-values with Bonferroni over **all** scanned candidates controls the family-wise error:
only survivors can be declared, so the declared set is a subset of `{rescored p ≤ α/n}`.
What the first stage costs is power, since a true term the first-stage statistic misses is
never rescored.

`logistic_kway(covariates)` is the worked example. For the k-tuple and covariates C (e.g.
top PCs) it fits the log-linear model in which every lower-order term is a linear function
of C and the k-way term θ is constant, through its exact conditional likelihood: a
logistic regression of one site on intercept, C, every proper product of the other sites
and those products × C, with and without the full product. `G² = dev₀ − dev₁` against χ²₁.
It is the continuous analogue of the stratified common-effect test (lower-order terms free
per stratum, one shared k-way term); without covariates it reproduces the scan's g2, and
with stratum indicators at k = 2 it reproduces `g2_common`. On a synthetic continuous
gradient (`synth.binary_gradient`, M = 3,000–4,000, Fst 0.3) it calibrates where coarse
strata do not: at k = 2 (M = 4,000) the unstratified scan gives 4,609 Bonferroni hits and
λ_q95 15.3; two PC1 quantile bins leave 34 hits, λ_q95 1.65 and 11.9 % rejections at 5 %
on random candidates (4 or 8 bins calibrate); PC1 as a covariate gives 0 Bonferroni hits,
λ_q95 1.06 and 5.7 % rejections, at about 2 ms per survivor (`tests/test_twins_strata.py`,
`validation/results/human_strata.md`). The model assumes the covariates are linear on the
logit scale (`degree=2` adds squares) and the covariates must not be downstream of the
interaction.

## Missing data and complete-case counting

`Dataset.from_numpy(..., missing=...)` decides how a missing entry (an alignment gap, a
`./.` call) enters the 2^k tables:

- `major` imputes the locus's major symbol, `drop_site` drops loci with more than
  `max_missing` missing and imputes the rest, `symbol` makes "missing" a symbol of its own.
  All three put the missing samples into the tables.
- `complete_case` (M7.3) puts them nowhere. Each candidate's table is counted over its
  **complete set**, the samples observed at all k of its loci:
  `N(T) = popcount(AND_{j∈T} v_j AND AND_{j∉T} p_j)` with value bits `v` (0 where missing)
  and presence bits `p`, `N(∅) = m_complete`, cells by Möbius inversion. G², δ, z, the
  exact conditional p-value and the identifiability rule then apply to that table
  unchanged. A candidate whose complete set is smaller than `min_complete` (default 1) or
  whose table is unidentifiable scores 0 and counts in `n_unidentifiable`, so `n_testable`
  is the number of real tests. With sample strata each stratum uses its own complete set
  and is informative iff it holds at least `min_stratum_size` complete samples. The
  executable definitions are `hgsse.reference.complete_case_table` and
  `brute_force_scan_complete_case`.

**Why imputation fails when missingness is shared.** If the same samples are missing at
several loci (fragments in an alignment, a low-coverage batch), imputing them to one symbol
gives those samples the same value at all those loci. That shared pattern is a dependence
between the loci that is not in the observed data, and it reaches every order k. Treating
"missing" as a symbol (`symbol`) makes it worse, and `drop_site` only helps if the
threshold removes nearly every gappy locus.

**When complete-case is valid.** Let `R` be the event "observed at all k loci". The complete
set is distributed as `P(x | R) ∝ P(R | x) P(x)`. If `P(x)` has no k-way log-linear term and
`P(R | x)` factorises into terms each involving at most k − 1 of the k loci' values, the
product has no k-way term either: **complete-case preserves "no k-way interaction" whenever
the probability of being complete factorises into terms each involving ≤ k − 1 sites.** That
covers missingness that is completely at random, that depends on the sample (a fragment, a
batch, a clade gapped in a block of columns) but not on the values, that depends on each
locus's own value (e.g. a deletion allele that also causes no-calls), or that depends
jointly on any k − 1 of the values. It **fails only when missingness depends on all k values
jointly at full order** (selection on the k-way pattern itself): with
`P(R | x) ∝ exp(γ · parity(x))` the complete set carries an exact k-way term of size γ
(`tests/test_complete_case.py::test_documented_limit_joint_k_way_missingness`).

The sample-dependent case needs one qualification: if missingness depends on a sample
covariate that is itself associated with the values (a clade that is both gapped and
divergent), the complete set over-represents the other samples. That changes the mixture
of subpopulations a table sees, which is population structure (below), not a missing-data
artefact. Complete-case removes the gap artefact, not phylogeny or structure; combine it
with `strata=` for those.

**Cost.** 2^k AND-popcounts per candidate instead of 2^(k−1) (the presence half is shared
by the channels of a one-hot locus). Measured CPU throughput is 0.55–0.97 of an ordinary
scan. Each candidate has its own sample size `m_complete`, reported per hit, so power varies
with the missingness pattern, and the χ²₁ approximation is as good as the complete set is
large (see [Sparse cells](#sparse-cells)); `min_complete` drops candidates with too few
complete samples. CPU only (`device="cuda"` raises `NotImplementedError`; the default
`device="auto"` runs it on the CPU), metric g2 only,
and no `null="block_permute"`. Under `onehot` there is no gap channel: co-occurring indels
are not tested.

**Measurements.**

- Synthetic (the block-deletion generator of `tests/test_complete_case.py`; 20 datasets,
  M = 1500, L = 70, DNA, `major_minor`, six latent "fragment" groups each missing a block of
  4–10 loci in 25 % of samples, no dependence between loci; windows W = 8 / 6 / 5; λ_q95
  median [range], datasets with any Bonferroni hit; `test_block_deletions_*` assert the
  complete-case column and the imputation failure):

  | k | `major` | `symbol` | `drop_site@0.3` | `complete_case` |
  |---|---|---|---|---|
  | 2 | 6.80 [3.43, 10.8], 20/20 | 82.5 [48, 102], 20/20 | 4.97 [1.70, 7.48], 20/20 | 0.98 [0.89, 1.13], 0/20 |
  | 3 | 2.51 [1.39, 3.60], 20/20 | 30.0 [15.1, 37.5], 20/20 | 1.80 [1.10, 2.90], 19/20 | 1.01 [0.93, 1.12], 0/20 |
  | 4 | 1.41 [1.12, 1.87], 9/20 | 9.80 [4.40, 12.2], 20/20 | 1.27 [0.93, 1.69], 7/20 | 1.05 [0.95, 1.19], 1/20 |

- Raw protein alignments (four fold-switch families, `validation/results/msa.md` §1b),
  residue-shuffle null (residues permuted among the non-gap rows of each column, gaps
  kept), k = 2–4: complete-case λ_q95 0.98–1.06 with 0–1 Bonferroni hits per configuration
  (12 of 12 configurations pass the 0.9–1.15 / ≤ 5 gate), against λ_q95 13–640 and 1,328 to
  ≥ 20,000 hits for `major`, `symbol` and `drop_site@0.3/0.5`. `onehot` complete-case on
  the same nulls: λ_q95 1.00–1.07, except 1.24 at k = 4 on the gappiest family (sparse
  tables), 0–1 hits. On the real alignments complete-case keeps 2–32 × as many testable
  candidates as the cleaned alignments, and its inflation is of the same size as theirs
  (λ_q95 2.9–415 vs 2.9–891): it is phylogeny and co-evolution, not gaps. Clade strata on
  top lower the real-data λ_q95 to 1.7–51; on the null they stay at 0.98–1.09 for k ≤ 3
  but drift to 1.1–1.34 at k = 4, where few strata hold enough complete samples.
- HGDP chr21 genotypes (`validation/results/hgdp_missing.md`; 223 East Asian genomes,
  carrier indicator, 2,000 pericentromeric SNPs with 44 % missing calls that are only weakly
  shared between sites): on the shuffle null `major` gives up to 6 Bonferroni hits,
  complete-case none; complete-case λ_q95 is 1.07–1.25, the excess at k = 3 coming from
  sparse tables (median `m_complete` ≈ 40) and shrinking with `min_complete=50`.

**Recommendation.** For gappy alignments use `missing="complete_case"` rather than any
imputing policy; set `min_complete` (or `min_stratum_size` with strata) so tables have
enough samples, check `m_complete` of the hits, and add clade strata against phylogeny.
Cleaning the alignment first (below) remains valid and is needed for the GPU.

## Limitations

### Sparse cells

χ²₁ needs reasonably large expected cells. At high k with modest M this fails. On LD nulls
with M = 500 and MAF 0.05–0.5, asymptotic p-values reject **7.1 %** of random candidates at
nominal 5 % for k = 4, and **12.1 %** for k = 5. The exact conditional p-value controls
this conservatively, and the local null with the 95th-percentile λ lands near nominal. The
tuner's power check flags profiles whose expected smallest cell `M · MAF^k` at the median
MAF is below 5, and its pre-flight reports, per order, the estimated share of candidates
whose table is identifiable at all (a warning below 10 %; at k ≥ 4 on dense LD or rare
sites most candidates are not tests) and the median smallest cell of the testable tables. For sparse settings, prefer `log10_p_exact_bonf` or `log10_p_local_bonf`
over `log10_p_bonf`.

### Population structure

A mixture of subpopulations with different allele frequencies creates association between
sites that are unlinked within each subpopulation. The log-linear terms of a mixture are
not those of its components, so structure can create k-way terms as well. Measured
`lambda_gc` for a 2-population mixture (`test_mixture_inflation_by_order`; M = 4000, MAF
0.2–0.5, mean of 2 datasets):

| Fst | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|
| 0 | 0.94 | 1.03 | 1.01 | 1.01 | 1.08 |
| 0.05 | 2.31 | 1.00 | 1.01 | 1.03 | 1.15 |
| 0.1 | 5.18 | 1.06 | 1.03 | 1.08 | 1.27 |
| 0.2 | 16.2 | 1.30 | 1.13 | 1.21 | 1.48 |

Inflation is overwhelmingly a k = 2 effect, mild at k = 3–4, and mixed with sparse-cell
inflation at k = 5–6 (compare the Fst = 0 row).

The site-side local null restores the **bulk**: about 5 % of random candidates reject at
nominal 5 % after rescaling (`test_mixture_local_null_rescales_bulk_but_not_tail`). It does
**not** restore the **Bonferroni tail**. Tuples of strongly differentiated sites keep
genome-wide-significant scores, and in the synthetic experiments 87–100 % of structured
datasets at k = 2–3 and high Fst still produced Bonferroni-level false positives. Removing
this needs sample-side control: stratifying the samples by ancestry and fitting the
no-interaction model within strata (`scan(..., strata=labels)`, see
[Sample strata](#sample-strata-strata) below; it restores the Bonferroni rate on these
mixtures), or including ancestry covariates on the survivors (the two-stage hook,
[`hgsse.rescore`](#two-stage-correction-hgsserescore)). On real pooled ancestries the
inflation is not confined to k = 2 (see the real-data paragraph of
[Sample strata](#sample-strata-strata)): stratify at every order, and check λ_q95 by order
with `structure_report`.

### Related samples and phylogeny

All tests assume independent samples. Duplicates, relatedness, family structure, clonal
reproduction or a shared phylogeny (typical of bacterial, viral or protein-family
alignments) make sites co-vary through shared ancestry. The engine has no kinship matrix
and no phylogenetic weighting; lineage markers show up as interactions. What the
validation runs show (`validation/results/{selex,yeast,msa}.md`), and the tool for each
case (`hgsse.samples`, Python, outside the engine; no sample weights):

- **Exact duplicates → collapse them** (`collapse_duplicates`, scan `unique`). A row
  present c times adds its combination c times, at every order. PCR duplicates in HT-SELEX
  reads (ATF7, R/Y, k = 3): λ_gc ≥ 316 on all 20,000 reads (histogram-censored; 942 from
  random candidates) → 2.93 on the 11,912 distinct reads. The pre-flight line
  `ds.duplicate_report()` (also in `auto_tune`'s summary) gives the exact duplicate share
  and warns above 5 % (strongly above 20 %): SELEX raw reads gave up to 16,611 three-way
  Bonferroni hits that mostly vanished or failed to replicate after de-duplication.
- **Relatedness → one sample per related group** (`one_per_group`), **not strata.**
  Related samples inflate *even* orders and deflate *odd* ones when the relatives are
  complementary (yeast tetrads are 2:2 at every locus): on the BY×RM cross-chromosome null
  λ_gc is 1.26 / 0.88 / 1.06 / 0.98 at k = 2..5 on all 2,110 segregants and 1.04 / 1.00 /
  1.02 / 1.03 with one segregant per true tetrad. Families as strata do not work: tetrads
  (≤ 4 spores) are all below the default `min_stratum_size` = 20, so nothing is tested;
  lowering it to 2 makes things worse (λ_gc 1.38 at k = 2, 3.96 at k = 3: the Neyman–Scott
  bias of a common effect over hundreds of tiny strata), and 4 samples cannot identify a
  2^k table at k ≥ 4. Inferring the groups from identity-by-state (`relatedness(...,
  group="low")`) is precise but incomplete when relatives' IBS overlaps the unrelated
  distribution (yeast: pair precision 0.89, recall 0.45 against the true tetrads; λ_gc at
  k = 2 1.14 with one per inferred group). Check the allele-frequency dispersion and the
  IBS tails (`relatedness`) before scanning a cross or a family sample.
- **Redundancy and clades in alignments → identity clusters**, as a filter (one
  representative per cluster, `identity_clusters(...).representatives`) or as strata
  (`strata_from_groups(clusters.labels)`, small clusters merged into one remainder). On
  cleaned protein alignments (four fold-switch families, k = 2–4) both reduce the
  inflation without removing it. A 62 % identity filter lowers λ_gc at k = 3 to 0.29–0.68
  of a random subset of the same size. Clade strata (identity clusters at 0.4 or 0.5,
  clusters < 20 merged) lower λ_q95 to a median 0.33 / 0.30 of its unstratified value,
  about 74 % of its excess over the residue-shuffle null, and Bonferroni hits from 27,477
  to 7,402 / 4,375 (summed over alignments and orders); size-matched random strata leave
  λ_q95 at 0.99. Stratified λ_q95 is still 1.7–88 (`validation/results/msa.md`, 3b).
  Strata keep every sample but cost power (cells split); shared ancestry *inside* each
  clade remains, so clade-stratified hits are not evidence of co-evolution without a
  phylogeny-aware null.
- **Gappy alignments → complete-case or clean first.** The shared gap pattern alone
  fabricates thousands of Bonferroni hits under every imputing missing-data policy
  (`major`, `symbol`, `drop_site`). `missing="complete_case"` removes it and keeps every
  column (see [Missing data](#missing-data-and-complete-case-counting)); cleaning
  (`clean_alignment`: drop gappy columns, then fragment rows) also restores λ ≈ 1 on the
  residue-shuffle null but can discard most columns.

### LD echoes of a true hit

When a true k-way interaction exists, tuples that share k−1 of its sites and replace the
last one with an LD neighbour carry a weaker copy of the signal. In the quick-start
example, the planted triple (120, 123, 127) has G² = 190. The next four hits are
(120, 124, 127), (119, 123, 127), (121, 123, 127) and (120, 122, 127), with G² 20–28. The
first of these passes Bonferroni (adjusted p ≈ 10⁻²·⁸). Hits are not independent
discoveries. `hits.clump(distance)` marks them: greedily by score, a hit whose every site
is within `distance` loci of the corresponding site of a stronger index hit is an echo of
it. This is index distance only; choose `distance` from the LD decay of the data, and
count index hits (not all hits) when comparing lists or estimating an FDR. Mapping clumps
to genes or loci is left to downstream tools.

### What a k-way term means

`g2` detects a non-zero k-way log-linear term in the sample distribution. Biological
interaction (epistasis, co-evolution) is one cause. Others are population structure,
relatedness, haplotype structure with few founder haplotypes, selection on combinations,
and genotyping or alignment artefacts that affect several sites together.

### Alphabet reduction

Binary reductions (`major_minor`, `R/Y`, `physicochemical`, ...) merge symbols, which
amounts to summing cells of a larger table. Log-linear interactions are **not collapsible**.
A k-way interaction among specific alleles can shrink or vanish after merging. Conversely,
merging alleles with different associations is a mixture over the merged categories, and
it can create a k-way term that the full table does not have. `onehot` avoids merging but
tests each channel combination separately: it has more candidates, sparser tables, and,
for biallelic sites, complementary channels that duplicate tests. Imputing missing data to
the major symbol (`missing="major"`) also biases tables, so use it only when missingness is
rare (or use `missing="complete_case"`). `reduction="auto"` chooses `major_minor` for strictly biallelic data, where it is
lossless.

**Complementary channels.** At a strictly biallelic locus the two one-hot channels are bit
complements over the valid samples, and every table containing one is a relabelling of the
table with the other: the tests are duplicates. `from_numpy(..., dedup_complements=True)`
(default) keeps the first channel of each such pair, generically (any reduction, any
alphabet); `n_complement_dropped` counts the dropped channels.

**Before the scan: `Dataset.alphabet_report()`** lists the symbols seen and, per locus,
how many pass `min_freq`, and gives the fraction of polymorphic loci that are multi-allelic
and the fraction of minor-allele mass a binary reduction merges. When a binary reduction is
applied to a >2-symbol alphabet and more than half the polymorphic loci are multi-allelic,
ingestion emits an `AlphabetWarning`.

**After the scan: `hits.verify(seq, ds)`** re-tests each hit on the raw symbols, so a
binary-reduction artefact can be told from an interaction among specific alleles:

- **Dominant pair (primary).** At each locus keep the two most frequent symbols; samples
  carrying another symbol (or missing) are dropped, and the 2^k table of the remaining
  samples is tested with the scan's g2 (asymptotic and exact-conditional p). A hit is
  *confirmed* when its exact p passes Bonferroni over the verified hits at level `alpha`. It
  is a single 1-df test per hit, comparable to the scan's.
- **Omnibus (secondary).** The full r₁ × … × r_k table of observed symbols is tested for
  the absence of the k-way term: the no-k-way log-linear model (all (k−1)-margins) is
  fitted by iterative proportional fitting, and G² is taken against the saturated table.
  The χ² reference with ∏(r_i − 1) df is unusable for sparse multi-symbol tables, so no
  nominal p-value is reported; the p-value is a parametric bootstrap (`n_boot`, default
  200: multinomial tables drawn from the fitted model and refitted; p = (1 + #{G²* ≥
  G²})/(n_boot + 1)). Tables beyond `max_omnibus_cells` are skipped.

On the four fold-switch alignments (`validation/results/msa.md`, section I; strongest 500
Bonferroni hits of each `major_minor` scan) the dominant-pair test confirms 0.78–0.97 of the
complete-case hits at k = 2, 0.39–0.69 at k = 3 and 0.02–0.10 at k = 4 (cleaned alignments:
0.53–0.92, 0.22–0.64, 0.01–0.09); the omnibus bootstrap rejects for nearly all of them. A
binary k-way term at k ≥ 3 is therefore mostly not a term among the two dominant residues.
An unconfirmed hit is not necessarily false: the interaction may involve a third residue,
which the omnibus test sees, or the dominant-pair subset may be too small.

### Validation on real data

The calibration statements above were first measured on synthetic data (Markov-chain LD
backgrounds, Balding–Nichols mixtures, planted log-linear interactions). Fourteen real-data
and simulation regimes have since been run by the scripts in `validation/`; the cross-regime
table, the treatment each regime needs and what the engine can and cannot claim are in
[validation/results/SUMMARY.md](../validation/results/SUMMARY.md), generated from the JSON
records by `validation/run_all.py`.

## Scope: what belongs at the endpoint

The engine tests k-way log-linear terms in the joint distribution of the rows it is given.
Several decisions that determine what those rows mean are made before the scan, by the
calling tool, and stay there. The engine documents them; it does not implement them.

**Stays with the calling tool.**
- *Choice of reference.* Which library, cohort or background is the comparison (an
  unselected library, the input library of a deep mutational scan, a population panel).
  When the question is "does the term differ between selected and reference", that is a
  group contrast (plan §18, M9; not yet built), not a scan of the selected rows alone.
- *Alignment and frame.* Motif alignment of sequencing reads, read-frame and offset
  choices, multiple-sequence-alignment construction and column selection. Unaligned reads
  with a motif at variable offsets make every position covered by the motif dependent at
  every order (`validation/results/selex.md`, Finding 5); aligning on a PWM selects reads by
  an additive score and itself induces pairwise dependence.
- *Additive and global-nonlinearity controls, covariates.* An additive (or monotone
  global-epistasis) model of the phenotype, thresholded or weighted the same way as the
  data, is the control for any claim about phenotypic epistasis; treatment history, subtype
  or batch covariates belong in the model that produces the rows or in a two-stage rescoring
  (`hgsse.rescore.logistic_kway`), not in the scan.

**How a continuous phenotype becomes rows.** Thresholding a continuous phenotype
manufactures interactions: selecting the top of an additive phenotype creates log-linear
terms of every order among the sites with large main effects. On the GB1 four-site library
(`validation/results/gb1.json`, `comparisons`), with the top 10 % selected, an additive
model with the same threshold reproduces 76 of the 184 pairwise Bonferroni hits (41 %;
group `top10pct:obs_vs_additive_noiseless`, `frac_obs_bonf_reproduced` 0.413); with the top
5 % it reproduces 40 % (45 of 112), and with fitness ≥ 1 it reproduces 24 % (19 of 79). When
rows are instead resampled in proportion to fitness, the additive control reproduces 1 of
467 pairwise hits (0.2 %; `fitness_weighted_vs_additive_exp_weighted`) and the
global-epistasis control 3 of 467 (0.6 %; `fitness_weighted_vs_global_epistasis_weighted`).
Prefer weighting (resample rows in proportion to the phenotype, or to read counts) over a
threshold; if a threshold is used, report only the excess over an additive control
thresholded the same way (`validation/results/epistasis.md` shows the same for CH65). The
engine counts rows and has no row weights; resampling stands in for them (plan §19.2).

**A k-way term is conditional on what was not measured.** A "pure three-way" term is
conditional on every covariate that shaped the sample and is absent from the table. In the
HIVdb isolates (`validation/results/hivdb.json`, `pairwise_vs_threeway`) the drug regimens
that selected each isolate are not recorded, so the triples are terms of the sampled
isolates, not of a resistance mechanism. Only 2 of the 11 textbook triples (PI
M46I+I54V+V82A, z −7.46; I54V+V82A+L90M, z −6.24) carry an exact Bonferroni-significant
three-way term beyond their pairwise margins, and both are negative.

**Negative higher-order terms among co-selected sites are redundancy.** When sites are
strongly co-selected (large positive pairwise terms, here z 17–27 for the PI pairs above),
a negative three-way term means the triple is less over-represented than the three pairs
together predict on the log-linear scale: once two of the mutations are present the third
adds less. That reads as redundancy (diminishing returns) on this scale, not synergy, and
its sign can change under another scale or another selection.
