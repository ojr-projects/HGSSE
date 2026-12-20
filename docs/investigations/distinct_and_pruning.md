# Investigation: counting distinct tests, and pruning the enumeration

Status: investigation only; the engine is unchanged. Code and raw results are in
`validation/investigations/distinct_and_pruning/`. The tables below are copied from
`results/tables.md`, which `summarize.py` builds from the JSON files there.

## Summary

| question | recommendation | headline |
|---|---|---|
| Q1. Count distinct tests (LAMP's closed patterns) | **Don't build it into the engine.** Add at most a duplicate-column line to the pre-flight report. | Distinct row partitions / `n_testable` is 0.40 to 0.57 on dense marker panels with duplicate columns: yeast raw markers, 1000 Genomes common and rare at k = 2, 3. It is 0.74 to 0.91 there at k = 4. It is **1.000** on every one-hot dataset (SELEX, both MSAs at MAF 0.05 and 0.01) and on the LD-pruned yeast panel, and 0.92 to 0.97 on synthetic rare variants. That is a gain of 0.24 to 0.40 decades in the per-test threshold, or 0.16 to 0.40 decades on top of full Tarone, and only where duplicate columns exist. Westfall–Young captures it fully wherever WY applies. |
| Q2. Prune the enumeration (LAMP / FastCMH) | **Build it, CPU first.** It is an exact rule that never changes any output. | Share of candidates skipped by the exact prefix rule: **0 to 0.3 %** on dense data at k ≤ 4 (SELEX one-hot, MSA one-hot at MAF 0.05, pruned yeast). It is **41 to 89 %** at k = 3 on LD / rare data (1000 Genomes common 41 %, rare 74 to 89 %, synthetic rare 73 %) and **96 to 99.9 %** at k = 4 on the same data. Speed-up in a single-thread prototype: 0.94 to 1.05× on dense data, 1.4 to 4.2× at k = 3 on sparse data, 7 to 19× at k = 4, and 27 to 59× at k = 5. |

The rest of this document separates **measured** results (numbers from the scripts) from
**inferred** ones (arguments, cost estimates).

---

## Background: what the engine does today

### Testability and multiple testing

The `g2` test of a k-tuple conditions on its (k−1)-way margins. A table with an empty +1 cell
and an empty −1 cell is *unidentifiable*: its exact p is 1. Such a table is counted in
`n_evaluated` but not in `n_testable` (the "minimal Tarone" rule). `tarone="full"` (M12,
CPU) also bins a lower bound on each testable candidate's smallest attainable p and solves
Tarone's fixed point (`docs/STATISTICS.md` §Multiple testing, §Full Tarone).

### Does the engine skip work? (Q2a, measured from the code)

The engine **only counts testability. It evaluates every valid candidate's full table and
then marks it unidentifiable.** It skips work in only two places:

1. **Invalid columns** (MAF filter, complement dedup). The CPU simple path checks every
   column (`src/core/scan_cpu.cpp:174-183`). The fast path skips a whole prefix group when a
   prefix column is invalid (`scan_cpu.cpp:250-253`) and one last column at a time otherwise
   (`:263-266`). The GPU checks validity per prefix and per last option (`src/cuda/kernels.cu:119-161`).
2. **The g2 bound skip** (`scan_cpu.cpp:283-298`; GPU screen `kernels.cu:285-292`). It skips
   the Newton solve when an upper bound on G² cannot enter the top-K. The cell table has
   already been counted by then (`scan_cpu.cpp:275`), so no popcount work is saved.
   Unidentifiable tables are recorded before the bound test (`:277-281`) and counted on the
   GPU after the full count (`kernels.cu:250-257`).

**Partial ANDs: yes.** The CPU `PrefixKernel` (`src/core/counts.hpp:120-235`) keeps the
2^(k−1) AND-monomials of the first k−1 columns in a word-major buffer. It rebuilds the buffer
incrementally from the first changed prefix site (`counts.hpp:142-163`) and already knows the
prefix popcounts `n_prefix_` before any last column is touched. Each candidate then costs
2^(k−1) AND+popcount sweeps of its last column (`counts.hpp:166-210`). The prefix table, and
with it the pruning test, is therefore one 2^(k−1) Möbius transform per prefix channel
combination away, at no extra memory traffic.

The GPU kernel does not keep prefix state across work items. Each thread rebuilds the prefix
monomials word by word, in the same loop that sweeps its R last options
(`kernels.cu:201-222`). The prefix counts are known only once all the work is done.

The full-Tarone path calls `tarone_plain` after the table is counted (`scan_cpu.cpp:185, 276`).
The strata path (`StratPrefixKernel`, `scan_cpu.cpp:438-712`) and the complete-case path
(`CCPrefixKernel`, `:843-1113`) have the same structure: no pruning.

### Existing duplicate handling (relevant to Q1)

- `Dataset.from_numpy(dedup_complements=True)` is the default (`python/hgsse/dataset.py:520,
  773`). It invalidates one of two channels of a locus that are exact bitwise complements,
  such as both one-hot channels of a biallelic site. This already removes the within-site
  part of distinct-test counting for one-hot data. That is why the SELEX and MSA rows below
  show no duplicates at all.
- Nothing deduplicates identical columns at *different* loci (perfect LD).

---

## What the competitors do (from source; read-only, untrusted)

Sources were unpacked into a scratch directory and deleted afterwards. Paths are relative to
the tarballs in `hgsse_pub_data/tool_lamp`, `tool_fastcmh` and `tool_casmap`.

**Closed patterns.** In LAMP (Python and LAMPLINK), an itemset (an AND of binary items) is
*closed* when no superset has the same *support set* (the set of rows containing it). The
test is a 2×2 Fisher / χ² / Mann–Whitney table of "row contains the pattern" against the
label. It is a function of the support set and the labels only
(`lamplink-master/functions/Functions4fisher.cpp:147-150`), so all itemsets with one support
set are literally the same test, and counting closed itemsets loses nothing. Two details
matter for us:

- **LAMP restricts to closed patterns only when the arity is unlimited.** With an arity
  limit (our setting: fixed k) it runs LCM in `F` (all frequent itemsets) mode with `-u k`.
  This is in `lamp-master/frepattern/frequentPatterns.py:185-205` and
  `lamplink-master/frepattern/LCM.cpp:189-209`. The closure of a k-pattern can have more
  than k items, so closed-pattern counting does not combine with a fixed order.
- CASMAP's itemset miner counts an itemset as testable only when it is closed
  (`r_out < current_support`, `CAsMap-master/libsigpatsearch/SignificantItemsetSearchFacs.cpp:326-331`).
  The interval mode (FastCMH, and CASMAP intervals) does **no** dedup of intervals with
  identical OR-supports (`SignificantIntervalSearchFastCmh.cpp:97-102, 156-164`).

**Pruning.** LAMP's minimal attainable p ψ(x) falls with the support x
(`Functions4fisher.cpp:86-139`), and support can only shrink when items are added. A
support floor λ therefore prunes every extension. λ rises monotonically while the testable
count reaches α/ψ(λ) (LCM-LAMP, `lcm53/itemset.c:351-383`). CASMAP / FastCMH use a CMH
minimum-p *envelope*, a lower bound over all subsets of the support
(`SignificantFeaturesSearchTaroneCmh.cpp:207-264`). The threshold δ only falls, via
`while (m·δ > α) decrease_threshold()` (`SignificantFeaturesSearch.h:373-374`), and pruned
nodes are re-checked when popped. Every one of these tools tests a single derived binary
feature (an AND of items, or an OR over an interval) against a label. None builds a
multi-cell table over item combinations, which is what our k-way statistic needs.

**Westfall–Young.** LAMPLINK's FastWY (`FastWYCore.cpp:207-369`) and FastCMH-WY permute
labels and use ψ to stop early per permutation. CASMAP has no WY.

---

## Q1. Counting distinct tests

### Q1a. The right equivalence for our statistic

LAMP's equivalence is "same support set". Its statistic depends only on the support set and
the labels. Our `g2` (and its exact p) depends on the **whole labelled 2^k table**: which
rows fall in which of the 2^k cells. With `contrast=` it depends on that table per group, and
with `strata=` per stratum. Two candidates are the same *test*, with the same rejection
event for every possible data set they could come from, only if their row → cell maps agree
up to the symmetries of the statistic:

- reordering the sites, which permutes cells and leaves G² and the exact p unchanged;
- complementing one site's column, which maps x ↔ x ⊕ e_j, flips the sign of the k-way term
  and leaves G² and the two-sided exact p unchanged.

**Claim.** Two candidates have identical labelled partitions up to these symmetries **iff**
they have the same multiset of column classes. A column class is a set of columns that are
identical or bitwise complementary over the samples.

*Proof.* (⇐) Replacing a column by an identical one changes nothing. Replacing it by its
complement is a site complement. (⇒) Column j of a candidate is recovered from its labelled
partition as the union of the cells with bit j = 1, so equal partitions up to permutation and
complement mean equal columns up to permutation and complement. ∎

So "identical partition" reduces to column-level duplicates. Counting it needs only a class
id per column. (For strata or contrast, the class must hold within every group or stratum,
which it does for identical columns.)

**Identical counts are not the same test.** Two candidates on different row partitions can
have the same count table and so the same p-value *on this data set*. Under resampling, though,
their tables are different random variables, and their rejection events are different
events. The union bound behind Bonferroni, P(∪ A_i) ≤ Σ P(A_i), can merge A_i and A_j only if
A_i = A_j as events. Merging by "equal observed counts" is a data-dependent shrinking of the
denominator with no such coincidence of events. The simulation below shows it fails:
FWER 0.20 at α = 0.05.

### Q1b. Measurements on real data

Every candidate of the window topology is enumerated (no sampling). Cell tables are
recounted in NumPy and cross-checked against the engine's `n_evaluated` and
`n_unidentifiable`, which match exactly in every row. Distinct partitions are the distinct
sorted class multisets. Distinct count tables are taken up to site permutation and
complement (k ≤ 4 only). Ratios are against `n_testable` (the minimal-Tarone denominator)
and against `n_evaluated`.

Datasets (builders in `datasets.py`):

- **yeast_raw3000**: BYxRM segregants, M = 2110, the first 3000 markers in genome order.
  Dense markers with perfect-linkage blocks.
- **yeast_pruned435**: the validation's pruned marker set.
- **1kG_common_EUR1500**: 1000 Genomes chr21 EUR haplotypes, M = 842, the first 1500 SNPs of
  the `validation/human_ld.py` cache.
- **1kG_rare_EUR**: 3000 consecutive chr21 SNPs with EUR minor count ≥ 2, at engine
  `min_maf` 0.002 and 0.01.
- **synth_rare**: M = 2000, log-uniform frequencies in [1/M, 0.05], 30 % of sites noisy
  copies of a nearby site.
- **SELEX_ALX3_onehot**: HT-SELEX foreground after duplicate collapsing, M = 9752.
- **MSA_3uyi / MSA_4aal onehot**: the Pfam-style MSAs of `validation/msa.py`, M = 19,917 / 16,449.
  `min_maf` 0.05 as in the validation, plus 0.01 for 3uyi.

| dataset | k | W | n_evaluated | n_testable | column classes / valid cols | distinct partitions / n_testable | distinct partitions / n_evaluated | distinct count tables (canon.) / n_testable | n_testable_tarone / n_testable |
|---|---|---|---|---|---|---|---|---|---|
| yeast_raw3000 | 2 | 50 | 148,725 | 148,725 | 0.736 | 0.552 | 0.552 | 0.131 | 1.000 |
| yeast_raw3000 | 3 | 30 | 1,296,010 | 250,803 | 0.736 | 0.514 | 0.440 | 0.470 | 0.010 |
| yeast_raw3000 | 4 | 12 | 657,855 | 45 | 0.736 | 0.533 | 0.434 | 0.533 | 1.000 |
| yeast_pruned435 | 2 | 50 | 20,475 | 20,475 | 1.000 | 1.000 | 1.000 | 0.487 | 1.000 |
| yeast_pruned435 | 3 | 30 | 180,235 | 180,234 | 1.000 | 1.000 | 1.000 | 1.000 | 0.997 |
| yeast_pruned435 | 4 | 12 | 93,555 | 92,873 | 1.000 | 1.000 | 1.000 | 1.000 | 0.901 |
| yeast_pruned435 | 5 | 8 | 29,946 | 8,557 | 1.000 | 1.000 | 1.000 | – | 0.082 |
| 1kG_common_EUR1500 | 2 | 50 | 73,725 | 73,725 | 0.607 | 0.401 | 0.401 | 0.334 | 1.000 |
| 1kG_common_EUR1500 | 3 | 30 | 643,510 | 202,626 | 0.607 | 0.496 | 0.311 | 0.467 | 0.269 |
| 1kG_common_EUR1500 | 4 | 12 | 327,855 | 2,197 | 0.607 | 0.742 | 0.343 | 0.735 | 0.208 |
| 1kG_rare_EUR_maf0.002 | 2 | 50 | 148,725 | 148,725 | 0.631 | 0.493 | 0.493 | 0.138 | 0.478 |
| 1kG_rare_EUR_maf0.002 | 3 | 30 | 1,296,010 | 20,942 | 0.631 | 0.572 | 0.418 | 0.546 | 0.188 |
| 1kG_rare_EUR_maf0.002 | 4 | 12 | 657,855 | 54 | 0.631 | 0.907 | 0.482 | 0.889 | 0.222 |
| 1kG_rare_EUR_maf0.01 | 2 | 50 | 87,775 | 87,775 | 0.605 | 0.400 | 0.400 | 0.262 | 0.928 |
| 1kG_rare_EUR_maf0.01 | 3 | 30 | 765,745 | 58,225 | 0.605 | 0.515 | 0.309 | 0.495 | 0.227 |
| 1kG_rare_EUR_maf0.01 | 4 | 12 | 389,675 | 313 | 0.605 | 0.792 | 0.352 | 0.789 | 0.281 |
| synth_rare | 2 | 50 | 13,825 | 13,825 | 0.960 | 0.924 | 0.924 | 0.288 | 0.996 |
| synth_rare | 3 | 30 | 122,380 | 6,205 | 0.960 | 0.973 | 0.896 | 0.907 | 0.044 |
| SELEX_ALX3_onehot | 2 | 19 | 3,040 | 3,040 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SELEX_ALX3_onehot | 3 | 19 | 72,960 | 72,960 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| SELEX_ALX3_onehot | 4 | 19 | 1,240,320 | 1,240,320 | 1.000 | 1.000 | 1.000 | 1.000 | 0.994 |
| SELEX_ALX3_onehot | 6 | 7 | 1,146,880 | 786,251 | 1.000 | 1.000 | 1.000 | – | 0.255 |
| MSA_3uyi_onehot | 3 | 8 | 418,505 | 418,505 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 |
| MSA_3uyi_onehot | 4 | 6 | 1,113,656 | 1,085,639 | 1.000 | 1.000 | 1.000 | 1.000 | 0.700 |
| MSA_3uyi_onehot | 5 | 5 | 1,046,266 | 614,443 | 1.000 | 1.000 | 1.000 | – | 0.270 |
| MSA_4aal_onehot | 4 | 6 | 1,101,539 | 1,044,864 | 1.000 | 1.000 | 1.000 | 1.000 | 0.585 |
| MSA_3uyi_onehot_maf0.01 | 3 | 4 | 1,725,416 | 1,701,731 | 1.000 | 1.000 | 1.000 | 1.000 | 0.742 |
| MSA_3uyi_onehot_maf0.01 | 4 | 3 | 3,119,288 | 1,023,694 | 1.000 | 1.000 | 1.000 | 1.000 | 0.129 |

The k = 5, 6 rows of the dense-panel datasets have `n_testable` = 0, and the remaining rows
are omitted here. All rows are in `results/tables.md`.

**Distinct partitions on top of full Tarone** (exact unbinned p_min of every testable
candidate in Python, α = 0.05; Tarone run over all testable candidates and over one
representative per class):

| dataset | k | n_testable | D_partition | j* Tarone | j* Tarone over partitions | engine j* (binned) | gain partition vs testable (decades) | gain Tarone vs testable | extra gain of partitions on top of Tarone |
|---|---|---|---|---|---|---|---|---|---|
| yeast_raw3000 | 3 | 250,803 | 128,958 | 2,437 | 1,477 | 2,445 | 0.29 | 2.01 | 0.22 |
| 1kG_common_EUR1500 | 3 | 202,626 | 100,565 | 54,456 | 32,729 | 54,496 | 0.30 | 0.57 | 0.22 |
| 1kG_common_EUR1500 | 4 | 2,197 | 1,630 | 457 | 317 | 457 | 0.13 | 0.68 | 0.16 |
| 1kG_rare_EUR_maf0.01 | 2 | 87,775 | 35,119 | 81,455 | 32,402 | 81,455 | 0.40 | 0.03 | 0.40 |
| 1kG_rare_EUR_maf0.01 | 3 | 58,225 | 29,987 | 13,227 | 7,677 | 13,231 | 0.29 | 0.64 | 0.24 |
| 1kG_rare_EUR_maf0.002 | 2 | 148,725 | 73,360 | 71,112 | 33,241 | 71,113 | 0.31 | 0.32 | 0.33 |
| 1kG_rare_EUR_maf0.002 | 3 | 20,942 | 11,987 | 3,934 | 2,566 | 3,938 | 0.24 | 0.73 | 0.19 |
| synth_rare | 3 | 6,205 | 6,039 | 275 | 274 | 275 | 0.01 | 1.35 | 0.00 |

Our unbinned j* is never above the engine's binned j*; the gap is at most 0.004 decades, in
line with M12.

**Reading.**

- Duplicate tests come almost entirely from **perfect-LD duplicate columns** in dense marker
  panels. On those panels about 25 to 40 % of columns are redundant, which roughly halves
  the denominator at k = 2, 3 (0.24 to 0.40 decades).
- Once a panel is LD-pruned (yeast_pruned435) the saving is zero. The yeast validation
  already scans a pruned set.
- One-hot data (SELEX, MSA) has **no** duplicate partitions. Within-locus complements are
  already removed by `dedup_complements`, and identical columns at different positions do
  not occur.
- Counting identical *count tables* would give much larger "savings" (0.13 to 0.33 at k = 2),
  but it is invalid (Q1d).

### Q1c. Can it be computed cheaply during the scan? (inferred, with costs)

- **Column classes up front: trivial.** It takes one hash per column, O(M·n_cols), the same
  cost class as the existing row-duplicate report (`ds.duplicate_report()`, about 0.7 s for
  2,000 × 200,000). It gives an exact lower bound on the saving: column classes / valid
  columns, in the table above.
- **The exact distinct count D among testable candidates.** Testability is a class
  invariant, since equal partitions give equal tables up to symmetry. So
  D = #(testable candidates that are the canonical representative of their class), and no
  hash set is needed. A candidate is non-canonical if replacing one of its columns by an
  earlier member of the same class gives another candidate of the family (a topology
  membership test).
  - Counting only such single-substitution witnesses can miss duplicates. The count is then
    ≥ D, which is still a valid, conservative denominator.
  - In-kernel cost: k lookups in a `prev_same_class[col]` array per candidate. The
    membership test runs only for candidates that have a duplicate-class column.
  - It is GPU-compatible: read-only arrays, no hashing. Hashing whole tables in the kernel
    would cost O(n_testable) memory and is not needed.
- **Saving compute.** Evaluating only the representatives would save the
  1 − D/n_evaluated share of compute (45 to 70 % on dense panels). That needs a
  class-aware enumeration, which the positional topology tables do not support. Not worth
  it: LD-pruning the input gets the same result.
- Build estimate: CPU and GPU counter plus a new column (`n_distinct_testable`,
  `log10_p_exact_distinct_bonf`), multiplicity annotation on hits (`n_equivalent`) and tests
  come to about 3 to 4 agent-days. Combining with `tarone="full"` (a histogram over
  representatives only) adds about 1 day.

### Q1d. Validity

**Argument.** Let E be the column-class structure of the data. Given E, every candidate in a
class has the same exact p, so "candidate i rejects" equals "its class rejects". Bonferroni
over the D(E) classes is valid conditional on E if each class's p-value is super-uniform
given E. Full Tarone over one representative per class is valid under the same condition: it
is Tarone over a set of hypotheses, and the duplicates add only events already counted.

The step that is not proven is the conditional validity of p given E. E is a function of the
data, and for overlapping candidates the column equalities can involve the candidate's own
columns. It is the same kind of caveat as the existing ones: `n_testable` and the
full-Tarone count are also data-dependent, and their validity likewise rests on simulation
(STATISTICS.md §Full Tarone). For *structural* duplicates (markers with no recombination
between them in the sample), E is fixed by the design and the argument is clean.

**Simulation** (`sim_fwer.py`, 1,000 null replicates per design, every candidate
enumerated, exact p from the engine). A rejection counts as false only for tuples of
distinct base columns: at k = 2, two copies of one base column are a real perfect
association. The values are FWER, with the one-sided 95 % Clopper–Pearson upper bound in
brackets.

| design | k | mean n_testable | mean D_partition | mean D_counts | α | minimal (`n_testable`) | partition | counts | full Tarone | Tarone over partitions |
|---|---|---|---|---|---|---|---|---|---|---|
| dup_indep: 30 independent columns, each 1–6 copies (half complemented), M = 400 | 2 | 995 | 117 | 114 | 0.05 | 0.004 (≤0.009) | 0.028 (≤0.038) | 0.030 (≤0.040) | 0.004 (≤0.009) | 0.028 (≤0.038) |
| | 2 | | | | 0.2 | 0.014 (≤0.022) | 0.126 (≤0.145) | 0.129 (≤0.148) | 0.014 (≤0.022) | 0.126 (≤0.145) |
| dup_indep | 3 | 1907 | 115 | 115 | 0.05 | 0.002 (≤0.006) | 0.030 (≤0.040) | 0.030 (≤0.040) | 0.002 (≤0.006) | 0.030 (≤0.040) |
| | 3 | | | | 0.2 | 0.004 (≤0.009) | 0.137 (≤0.156) | 0.137 (≤0.156) | 0.004 (≤0.009) | 0.137 (≤0.156) |
| dup_ld: Markov-chain base columns (LD, no 3-way term), copies as above | 3 | 1906 | 114 | 114 | 0.05 | 0.001 (≤0.005) | 0.022 (≤0.031) | 0.022 (≤0.031) | 0.001 (≤0.005) | 0.025 (≤0.035) |
| | 3 | | | | 0.2 | 0.004 (≤0.009) | 0.095 (≤0.112) | 0.095 (≤0.112) | 0.005 (≤0.010) | 0.099 (≤0.116) |
| sparse: 60 independent columns, freq 0.02–0.08, M = 300 | 2 | 981 | 981 | 464 | 0.05 | 0.015 (≤0.023) | 0.015 (≤0.023) | 0.031 (≤0.042) | 0.016 (≤0.024) | 0.016 (≤0.024) |
| | 2 | | | | 0.2 | 0.060 (≤0.074) | 0.060 (≤0.074) | 0.129 (≤0.148) | 0.060 (≤0.074) | 0.060 (≤0.074) |
| sparse | 3 | 535 | 535 | 499 | 0.05 | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.022 (≤0.031) | 0.022 (≤0.031) |
| sparse_dup: 25 sparse columns, 1–4 copies | 3 | 386 | 37 | 36 | 0.05 | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.013 (≤0.021) |
| | 3 | | | | 0.2 | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.000 (≤0.003) | 0.002 (≤0.006) | 0.065 (≤0.079) |
| **fixed_mac**: 60 independent columns, each exactly 3 ones in M = 300 | 2 | 990 | 990 | **2** | 0.05 | 0.000 (≤0.003) | 0.000 (≤0.003) | **0.201 (≤0.223)** | 0.000 (≤0.003) | 0.000 (≤0.003) |
| | 2 | | | | 0.2 | 0.201 (≤0.223) | 0.201 (≤0.223) | **1.000** | 0.201 (≤0.223) | 0.201 (≤0.223) |

- **Partition dedup stayed at or below α** in every design, alone and combined with full
  Tarone. It recovers most of the conservatism that duplicates impose: at k = 3 in dup_indep,
  FWER goes from 0.002 to 0.030 at α = 0.05.
- **Count-table dedup is anti-conservative**. In the fixed_mac design all tables share their
  margins, so D_counts ≈ 2 while the tests are nearly independent, and FWER is 0.20 at
  α = 0.05.

### Q1e. Is it subsumed by Westfall–Young? (inferred)

Yes, wherever WY applies. For `contrast=` (permuting group labels), or any design with an
exchangeable label, duplicate tuples have identical statistics in every permutation, so the
max-statistic distribution is unchanged by duplicates. WY therefore counts each class once
automatically, and also exploits partial correlation, which distinct counting cannot.

For plain `g2` with no label there is no exchangeable unit to permute, and distinct counting
would be the only way to recover the 0.24 to 0.40 decades on unpruned dense panels. The
standard practice of LD-pruning to unique markers removes the same duplicates before the
scan.

### Q1 recommendation

**Don't build it into the engine.** The gain exists only on unpruned dense marker panels
(about 0.3 decades). It is zero on one-hot, MSA and pruned data. It is subsumed by WY for
contrast scans, and LD pruning removes it for free.

A cheap, useful alternative (about 0.5 agent-days) is a duplicate-*column* line in the
pre-flight report, the sibling of `duplicate_report()` for rows. It would report
`n_column_classes / n_valid_cols` and point users to pruning, and it touches no engine code.
Count-table dedup must not be offered.

---

## Q2. Pruning the enumeration

### Q2b. The sound pruning condition for our statistic

**Prefix rule (exact, for minimal Tarone).** Let c′ be the 2^(k−1) table of a candidate's
first k−1 sites (its prefix). Each prefix cell y splits into the two k-cells (y,0) and (y,1).
They differ in one bit, so they have **opposite** signs s_x. If c′_y = 0, both are empty: an
empty +1 cell and an empty −1 cell, so every extension of the prefix is unidentifiable. The
argument applies again at every depth: an empty cell in a j-site partial table stays empty in
every extension, so the whole subtree can be skipped.

More generally, an empty cell in **any** lower-order margin of the candidate (any pair, any
(k−1)-subset) implies unidentifiable. That gives the **pair rule**: precompute, for column
pairs within the window, whether their 2×2 table has an empty cell. For k ≥ 3, a last column
that forms an empty pair with any prefix column is unidentifiable, so its sweep can be
skipped. At k = 2 the pair is the whole table, and one empty cell does not make it
unidentifiable, so the rule does not apply.

The rules are sufficient, not necessary: for k ≥ 3 a +1 and a −1 cell can both be empty
without any margin cell being empty. Both are **exact**: a skipped candidate is unidentifiable
by proof, never testable. Every assertion in `measure.py` checked "prefix-empty ⇒
unidentifiable" on every enumerated candidate, 26.7 M in total.

- **Strata.** A stratum is uninformative when its table is unidentifiable or the stratum is
  below `min_stratum_size`. A candidate is untestable when no stratum is informative. A prefix
  can therefore be skipped when **every** active stratum's prefix table has an empty cell.
  This is sound by the same argument per stratum, and checked against the engine's
  `n_unidentifiable` in `measure_strata.py`.
- **Contrast.** A candidate is untestable with fewer than two informative groups (a group is
  informative if one of its cells is). Skip when at most one group has a cell whose prefix
  table has no empty cell (and is large enough). Sound by the same argument. Not measured.
- **Complete-case.** The complete set of an extension is a subset of the prefix's complete
  set, so cells can only shrink. Empty prefix cells stay empty, and a prefix complete count
  below `min_complete` stays below it. Sound.
- **Full Tarone.** The smallest attainable exact p of an extension is bounded from below by
  the prefix table. Write W for the support width of u, and S for the set of cells of one
  sign, so that each prefix cell holds exactly one S-cell. Then
  `W ≤ m0 = min_y c′_y`, and

      P(endpoint e) ≥ 1 / ((W+1) · max_u w(u)/w(e)),   w(u)/w(e) ≤ Π_{x∈S} (c^e_x)^W ≤ Π_y (c′_y)^W

  so `log10 p_min ≥ −log10(m0+1) − m0 · Σ_y log10 c′_y` for every extension. The bound was
  checked against the exact p_min on 6,848 candidates (prunable and small-support samples)
  with **0 violations**.
  - The bound is tight in the worst case. A k = 3 table with all −1 cells empty and +1 cells
    (1, a, b, c) has width 1 and p_min ≈ 1/(abc), so the k-way test can reach
    p ≈ M^−(2^(k−1)−1) even at width 1. This makes it weak in practice: it adds only 0 to
    4 points of pruning beyond the prefix rule (table below).
  - It is valid with a *running* Tarone threshold, in the way LAMP and CASMAP use theirs.
    Partial counts never exceed the final counts, so the running j only grows towards j*,
    and a candidate pruned at threshold α/j_running has p_min > α/j* and cannot enter the
    family.
  - The pruned candidates must then be missing from the histogram, so
    `ScanResult.tarone_count(alpha)` would no longer be valid at larger α.
  - **Not recommended:** little gain, and it complicates M12's "valid at every α" property.
    The prefix rule needs none of this: unidentifiable candidates are already outside the
    Tarone histogram.

### Q2c. Measurements

**Share of candidates (and of popcount work) that would be skipped.** Every candidate is
enumerated. The work estimate charges one prefix build per distinct prefix column tuple and
keeps it; it is a lower bound for recursive pruning, which also skips prefix builds.

| dataset | k | W | n_evaluated | unidentifiable | prefix-empty (exact skip) | any (k−1)-margin empty | prefix rule + Tarone bound at final j* | popcount work skipped (prefix rule, one level) |
|---|---|---|---|---|---|---|---|---|
| yeast_pruned435 (dense) | 3 | 30 | 180,235 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| yeast_pruned435 | 4 | 12 | 93,555 | 0.007 | 0.003 | 0.006 | 0.003 | 0.002 |
| yeast_pruned435 | 5 | 8 | 29,946 | 0.714 | 0.320 | 0.513 | 0.320 | 0.213 |
| yeast_pruned435 | 6 | 8 | 23,940 | 0.999 | 0.969 | 0.998 | 0.969 | 0.596 |
| yeast_raw3000 (perfect-LD blocks) | 3 | 30 | 1,296,010 | 0.806 | 0.110 | 0.213 | 0.110 | 0.103 |
| yeast_raw3000 | 4 | 12 | 657,855 | 1.000 | 0.996 | 1.000 | 0.996 | 0.796 |
| 1kG_common_EUR1500 | 3 | 30 | 643,510 | 0.685 | 0.413 | 0.654 | 0.454 | 0.387 |
| 1kG_common_EUR1500 | 4 | 12 | 327,855 | 0.993 | 0.958 | 0.993 | 0.958 | 0.766 |
| 1kG_rare_EUR_maf0.002 | 3 | 30 | 1,296,010 | 0.984 | 0.893 | 0.983 | 0.897 | 0.837 |
| 1kG_rare_EUR_maf0.002 | 4 | 12 | 657,855 | 1.000 | 0.999 | 1.000 | 0.999 | 0.799 |
| 1kG_rare_EUR_maf0.01 | 3 | 30 | 765,745 | 0.924 | 0.736 | 0.917 | 0.741 | 0.690 |
| 1kG_rare_EUR_maf0.01 | 4 | 12 | 389,675 | 0.999 | 0.992 | 0.999 | 0.992 | 0.794 |
| synth_rare | 3 | 30 | 122,380 | 0.949 | 0.733 | 0.949 | 0.733 | 0.687 |
| synth_rare | 4 | 12 | 64,295 | 1.000 | 0.998 | 1.000 | 0.998 | 0.798 |
| SELEX_ALX3_onehot | 4 | 19 | 1,240,320 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| SELEX_ALX3_onehot | 5 | 6 | 221,184 | 0.005 | 0.001 | 0.005 | 0.001 | 0.001 |
| SELEX_ALX3_onehot | 6 | 7 | 1,146,880 | 0.314 | 0.102 | 0.305 | 0.102 | 0.086 |
| MSA_3uyi_onehot (MAF 0.05) | 4 | 6 | 1,113,656 | 0.025 | 0.008 | 0.025 | 0.008 | 0.007 |
| MSA_3uyi_onehot | 5 | 5 | 1,046,266 | 0.413 | 0.178 | 0.412 | 0.178 | 0.146 |
| MSA_3uyi_onehot | 6 | 6 | 4,733,356 | 0.888 | 0.667 | 0.883 | 0.667 | 0.546 |
| MSA_4aal_onehot | 5 | 5 | 1,107,536 | 0.566 | 0.281 | 0.565 | 0.281 | 0.234 |
| MSA_3uyi_onehot_maf0.01 | 4 | 3 | 3,119,288 | 0.672 | 0.351 | 0.672 | 0.351 | 0.321 |

At k = 2, nothing is unidentifiable or prunable in any dataset. The k = 3 rows of SELEX and
MSA (MAF 0.05) are all 0.000.

**With five strata** (1000 Genomes chr21, all labelled haplotypes, M = 2744, super-populations
as strata, `min_stratum_size` 20):

| k | W | n_evaluated | untestable (strata) | prefix-empty in every stratum | unidentifiable pooled | prefix-empty pooled |
|---|---|---|---|---|---|---|
| 3 | 30 | 643,510 | 0.368 | 0.162 | 0.293 | 0.149 |
| 4 | 12 | 327,855 | 0.969 | 0.876 | 0.937 | 0.809 |
| 5 | 8 | 104,496 | 0.999 | 0.992 | 0.998 | 0.985 |

**Wall-clock (measured)**, `proto_prune.cpp`: a standalone single-thread C++ prototype of the
engine's CPU counting (word-major prefix monomials rebuilt incrementally, 2^(k−1)
AND+popcount sweeps per candidate, Möbius, unidentifiable test). It runs three modes: base
(as today); recursive prefix rule at every depth; and prefix rule plus the precomputed pair
table, whose cost is included. Times are best of 5. In every row all three modes give
identical `n_evaluated`, `n_unidentifiable` and a checksum over the identifiable tables.
**The machine was shared (load average about 16 during the run)**, so ±5 % differences are
noise.

| dataset | k | W | n_evaluated | unidentifiable | skipped by prefix rule | + pair rule | base s | prefix s | prefix+pairs s | speed-up prefix | speed-up prefix+pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| yeast_pruned435 | 3 | 30 | 180,235 | 0.000 | 0.000 | 0.000 | 0.0060 | 0.0063 | 0.0069 | 0.95× | 0.87× |
| yeast_pruned435 | 4 | 12 | 93,555 | 0.007 | 0.003 | 0.000 | 0.0074 | 0.0074 | 0.0077 | 1.00× | 0.96× |
| yeast_pruned435 | 5 | 8 | 29,946 | 0.714 | 0.320 | 0.000 | 0.0073 | 0.0057 | 0.0057 | 1.29× | 1.28× |
| yeast_pruned435 | 6 | 8 | 23,940 | 0.999 | 0.969 | 0.000 | 0.0133 | 0.0026 | 0.0027 | 5.05× | 4.96× |
| yeast_raw3000 | 3 | 30 | 1,296,010 | 0.806 | 0.110 | 0.102 | 0.0442 | 0.0433 | 0.0418 | 1.02× | 1.06× |
| yeast_raw3000 | 4 | 12 | 657,855 | 1.000 | 0.996 | 0.001 | 0.0732 | 0.0091 | 0.0094 | 8.02× | 7.75× |
| yeast_raw3000 | 5 | 8 | 209,496 | 1.000 | 1.000 | 0.000 | 0.0575 | 0.0015 | 0.0018 | 37.96× | 32.79× |
| 1kG_common_EUR1500 | 3 | 30 | 643,510 | 0.685 | 0.413 | 0.241 | 0.0112 | 0.0080 | 0.0064 | 1.39× | 1.74× |
| 1kG_common_EUR1500 | 4 | 12 | 327,855 | 0.993 | 0.958 | 0.017 | 0.0184 | 0.0026 | 0.0024 | 7.11× | 7.56× |
| 1kG_common_EUR1500 | 5 | 8 | 104,496 | 1.000 | 0.999 | 0.000 | 0.0196 | 0.0006 | 0.0007 | 31.54× | 26.87× |
| 1kG_rare_EUR_maf0.002 | 3 | 30 | 1,296,010 | 0.984 | 0.893 | 0.090 | 0.0232 | 0.0077 | 0.0067 | 3.01× | 3.45× |
| 1kG_rare_EUR_maf0.002 | 4 | 12 | 657,855 | 1.000 | 0.999 | 0.001 | 0.0378 | 0.0019 | 0.0023 | 19.46× | 16.63× |
| 1kG_rare_EUR_maf0.002 | 5 | 8 | 209,496 | 1.000 | 1.000 | 0.000 | 0.0432 | 0.0007 | 0.0010 | 59.31× | 45.27× |
| synth_rare | 3 | 30 | 122,380 | 0.949 | 0.733 | 0.216 | 0.0039 | 0.0016 | 0.0009 | 2.46× | 4.21× |
| synth_rare | 4 | 12 | 64,295 | 1.000 | 0.998 | 0.001 | 0.0054 | 0.0004 | 0.0005 | 12.24× | 11.86× |
| synth_rare | 5 | 8 | 20,636 | 1.000 | 1.000 | 0.000 | 0.0048 | 0.0001 | 0.0001 | 40.92× | 34.24× |
| SELEX_ALX3_onehot | 3 | 19 | 72,960 | 0.000 | 0.000 | 0.000 | 0.0074 | 0.0078 | 0.0076 | 0.94× | 0.97× |
| SELEX_ALX3_onehot | 4 | 19 | 1,240,320 | 0.000 | 0.000 | 0.000 | 0.2994 | 0.3027 | 0.2845 | 0.99× | 1.05× |
| SELEX_ALX3_onehot | 5 | 6 | 221,184 | 0.005 | 0.001 | 0.000 | 0.1254 | 0.1276 | 0.1362 | 0.98× | 0.92× |
| MSA_3uyi_onehot | 3 | 8 | 418,505 | 0.000 | 0.000 | 0.000 | 0.1047 | 0.1081 | 0.1118 | 0.97× | 0.94× |
| MSA_3uyi_onehot | 4 | 6 | 1,113,656 | 0.025 | 0.008 | 0.000 | 0.5993 | 0.6085 | 0.6114 | 0.98× | 0.98× |
| MSA_3uyi_onehot | 5 | 5 | 1,046,266 | 0.413 | 0.178 | 0.000 | 1.3839 | 1.1735 | 1.1823 | 1.18× | 1.17× |
| MSA_3uyi_onehot_maf0.01 | 3 | 4 | 1,725,416 | 0.014 | 0.005 | 0.008 | 0.3640 | 0.3788 | 0.3701 | 0.96× | 0.98× |
| MSA_3uyi_onehot_maf0.01 | 4 | 3 | 3,119,288 | 0.672 | 0.351 | 0.005 | 1.4237 | 0.9551 | 0.9412 | 1.49× | 1.51× |

**Reading.**

- On dense data (pruned genotypes at k ≤ 4, SELEX, MSA at k ≤ 4) the check costs one
  2^(k−1) Möbius transform per prefix. Any overhead is within noise: 0.94 to 1.00× for the
  prefix rule.
- On LD and rare-variant data, the speed-up at k = 3 is 1.4 to 3.0× (prefix rule) and 1.7 to
  4.2× (prefix + pair rule). At k = 4 it is 7 to 19×, and at k = 5 it is 27 to 59×.
- The pair rule helps only at k = 3, where the (k−1)-margins *are* pairs. There it closes most
  of the gap between "prefix-empty" and "unidentifiable".
- **Recursion matters at k ≥ 4.** One-level pruning, which skips only the last-site sweeps,
  is capped by the prefix-build work it cannot skip: about 0.8 of the work at k = 4 and about
  0.6 to 0.67 at k = 5, 6, in the work column above. The prototype skips whole subtrees
  under an empty partial table.
- On these data, the candidates skipped are exactly the untestable ones. Pruning does not
  find new hits. It makes scanning sparse data at high k, or over wide windows, cost about
  what its *testable* part costs. The engine already reports that part as `n_testable`, and
  the tuner's pre-flight estimates it.

**Expected wall-clock gain in the engine (inferred).**

- On the CPU the per-candidate sweep (`counts.hpp:166-210`) dominates. Unidentifiable
  tables already skip the g2 solve (`scan_cpu.cpp:277-281`), so the saving is essentially the
  swept share. The prototype speed-ups should carry over within a factor of about 1.5: the
  engine has more per-candidate overhead (record(), top-K) that pruning also removes, and
  multithreading over anchors is unaffected.
- With single-level pruning only, at k ≥ 4, expect at most 1/(1 − work fraction): about 4 to
  5×, not the prototype's 7 to 59×.

### Q2d. Compatibility (inferred from the code)

- **GPU.** Skipping inside a thread saves nothing: the prefix counts come out of the same
  word loop as the last-column counts (`kernels.cu:201-222`), and a warp runs in lockstep.
  The workable design is a **prefix pre-pass**:
  1. A small kernel (or the CPU) computes the prefix table of every (prefix placement,
     prefix channel combination). These are the existing work items `(gci, qp)`
     (`kernels.cu:114-116`). The cost is one (k−1)-order scan, about 1/(c·R) of the k-scan.
  2. It writes a compacted list of live items and bulk counts for dead ones (each dead item
     adds its valid last options to `n_eval` and `n_unid`).
  3. The main kernel iterates over the compacted list through one extra indirection instead
     of `bi → (si, item)` arithmetic.

  The topology stays fixed and regular. Only the work list is data-dependent. Recursive
  pruning is CPU-only in practice. Top-K survivors and the histogram are unaffected (below).
- **Top-K.** Unidentifiable candidates score 0. While the top-K is not full, or with no
  positive `min_score`, they can be *retained* (zero-score hits, ties broken by rank). To stay
  bit-identical, prune only when the thread's top-K is full with worst score > 0, or
  `min_score` > 0. This is the same gate the bound skip uses (`scan_cpu.cpp:284-287`).
  `truncated` stays exact if pruned candidates are counted as qualifying when
  `min_score` ≤ 0.
- **Histogram modes.**
  - Unidentifiable tables go to the z = 0 bin (`record()`, `scan_cpu.cpp:132-146`), so a bulk
    add of the pruned count is exact.
  - The stratified histogram (`local_null`) needs each candidate's (MAF bin, span bin), which
    are functions of the columns and loci only. A per-candidate integer loop is still needed,
    but no popcounts.
  - The GPU histogram gets the same bulk add from the pre-pass.
- **Reported counts.** `n_evaluated`, `n_unidentifiable`, `n_testable`,
  `n_skipped_invalid`, `n_testable_tarone` and the histograms are all **unchanged**. A new
  `extra["n_pruned"]`, like `n_bound_skipped`, would report the skipped count.
- **Full Tarone.** Compatible with no change: pruned candidates are unidentifiable and never
  enter the Tarone histogram. Using the p_min bound for pruning is not recommended (Q2b).
- **Tuner and allocator cost model.** The allocator models seconds as fixed cost +
  candidates / rate, with the rate calibrated on the dataset itself
  (`python/hgsse/allocator.py`, "Mode-aware cost").
  - With pruning, the rate becomes data-dependent per order and window. Without an update,
    the allocator **over-estimates** the cost of sparse high-k configurations, which is
    conservative: it buys fewer of them than it could.
  - Proper fix: the pre-flight sample `tuner.testable_fraction` already scores a random sample
    of candidates per configuration, and can also record the prefix-empty share f.
    The cost then becomes fixed + C·(1 − f)/rate + C_prefix/rate_prefix. About 1 agent-day
    including re-validation.

### Q2e. Build cost, API surface, validations

| piece | files | estimate |
|---|---|---|
| CPU one-level prefix rule in the three scanner paths | `src/core/scan_cpu.cpp` (FastScanner::flush, the strata scanner, the CC scanner), `src/core/counts.hpp` (expose prefix counts; per-stratum prefix counts in `StratPrefixKernel`) | 2 to 3 agent-days with tests (bit-identity against `path="simple"` and against pruning off, on sparse and dense fixtures) |
| CPU recursive pruning (skip prefix builds under an empty partial table) and the k = 3 pair table | restructure the placement grouping in `FastScanner::anchor`, which groups only by the first k−1 loci | +2 agent-days |
| GPU prefix pre-pass and compacted work list | `src/cuda/kernels.cu`, `kernels_strata.cu`, `scan_cuda.cpp` | 3 to 5 agent-days |
| Allocator / tuner cost term | `python/hgsse/tuner.py`, `allocator.py` | about 1 agent-day |

**API:** no required change. Optionally `scan(prune=True)` as the default, with a switch for
benchmarking, and `extra["n_pruned"]`.

**Validations to re-run:**

- No statistical validation changes, because outputs are bit-identical by construction.
  Re-run the test suite with a pruning on/off bit-identity check.
- Re-run the speed and cost results: `bench/` (RESULTS.md), `validation/allocator_cost.py`,
  `validation/allocator_plan_time.py`, and the M14 speed tables in
  `validation/head_to_head.py`. M14's yeast and GAMETES workloads are dense, so expect no
  change there.
- Tarone (`validation/tarone.py`) as a regression check.

---

## Recommended order (for these two items)

1. **Q2, CPU prefix rule, one level then recursive.** It is exact, carries no statistical
   risk, is invisible to every output, and is large on sparse data at k ≥ 3. Add the k = 3
   pair table at the same time.
2. **Q2 allocator cost term.** Small; lets the allocator use the speed.
3. **Q2 GPU pre-pass.** Only if sparse high-k GPU scans become a real workload. The GPU is
   already fast on dense data, where nothing is pruned.
4. **Q1: no engine work.** Add a duplicate-column pre-flight line, and leave the rest to
   Westfall–Young for contrast scans and to LD pruning for plain scans.

## Not verified / limits

- **Topologies.** No GPU run was made (none was needed). All measurements use window
  topologies. Split and dilated topologies are not measured, though the rule is the same.
- **Engine speed-ups.** Wall-clock is from a single-thread prototype, not the engine. Engine
  speed-ups are inferred. The machine was heavily shared (load about 16), so small
  differences are noise.
- **Contrast.** Prefix pruning with `contrast=` is argued, not measured.
- **Conditional validity of partition dedup.** It is argued, with the same caveat as the
  existing Tarone counts, and checked only by simulation (7 designs × 1,000 replicates).
- **Dataset coverage.**
  - Distinct-test ratios are measured on one window per (dataset, k), not on the validation
    suite's exact topologies.
  - The yeast raw slice is the first 3000 markers. The 1000 Genomes slices come from chr21.
  - The MSA "rare" variant is `min_maf` 0.01. The validations use 0.05.
- **Full-Tarone p_min bound.** Checked for soundness on 6,848 candidates. Its pruning share
  is reported at the *final* j*; a running threshold prunes less.
