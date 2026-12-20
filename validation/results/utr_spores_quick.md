# utr_spores (quick)

**ATG positive control: recovered at 32 of 48 adjacent position triples under the full hit rule (37 of 48 called in discovery); non-ATG hits passing the full rule: 0 at k = 3, 0 at k = 4 (total 0); k = 4 start-codon context passing the full rule: none (these contain an ATG, so they are not counted as non-ATG); arm-1 gates failed: G3 at P3, G5 (/utr/g3_model/n_iter: 190 vs 186); spore arm (structure-confounded by the pre-fixed lambda rule, not findings): 3 cross-chromosome k = 2 and 0 k = 3 Bonferroni calls (3 / 0 not near a flagged locus).**

## Arm 1: data layout

- lib1_GSM3130435: 326033 rows, UTR lengths {'50': 326033}, 14 fraction columns, read column `total_reads` quantiles [5.0, 192.0, 453.0, 890.0, 1488.0, 2161.0, 12126.0], rl quantiles [0.0, 3.852, 5.082, 7.09, 7.807, 8.159, 13.0]; header `, utr, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, total_reads, total, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, rl`
- lib2_GSM3130436: 351575 rows, UTR lengths {'59': 351575}, 12 fraction columns, read column `total` quantiles [2.0, 15.0, 78.0, 184.0, 328.0, 492.0, 2802.0], rl quantiles [0.0, 3.276, 4.628, 6.067, 6.771, 7.166, 12.0]; header `, utr, 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 010, 011, total, r_00, r_01, r_02, r_03, r_04, r_05, r_06, r_07, r_08, r_09, r_010, r_011, rl`
- library 2 suffix: {'ATGGGCGAA': 351575}; constructs shared: 323231; rl Pearson 0.9232, Spearman 0.8899 on 282472 shared filtered constructs: same plasmid library measured twice (technical replicate); the independent replicate is a random half of library-1 constructs.

Design: library 1 total_reads >= 200 (292043 constructs); low = rl <= 5.8484, high = rl > 7.6207; discovery A M = 29988 (high 14907), replicate B M = 29948 (high 15140); library-2 technical measurement of B: M = 14537 (high 347); post hoc with library 2's own tertiles: {'q1': 5.3373, 'q2': 6.5688, 'M': 24357, 'n_high': 11387}.

## Planning (tuner)

| scan | topology | candidates | testable frac | n_testable est | z thr | eps detectable |
|---|---|---|---|---|---|---|
| P3 | window(3, 49) | 1254400 | 1.0 | 1254400 | 5.4915 | 0.03171 |
| P4 | window(4, 8) | 620032 | 1.0 | 620032 | 5.3657 | 0.03099 |
| X4 | split((2,2), inner_w=1, gap_min=3, gap_max=None) | 264960 | 1.0 | 264960 | 5.2101 | 0.03009 |

X6 (R/Y, k = 6) choice: W = 49 (largest W with 3 x count / throughput <= 120 s and power check passed); table [{'W': 5, 'candidates': 45, 'est_seconds': 0.0, 'underpowered': False, 'affordable': True}, {'W': 8, 'candidates': 2380, 'est_seconds': 0.0, 'underpowered': False, 'affordable': True}, {'W': 12, 'candidates': 31020, 'est_seconds': 0.0, 'underpowered': False, 'affordable': True}, {'W': 16, 'candidates': 156520, 'est_seconds': 0.2, 'underpowered': False, 'affordable': True}, {'W': 24, 'candidates': 1239700, 'est_seconds': 1.8, 'underpowered': False, 'affordable': True}, {'W': 49, 'candidates': 15890700, 'est_seconds': 22.7, 'underpowered': False, 'affordable': True}]

G3 model: {'converged': True, 'n_iter': 186, 'train_logloss': 0.229, 'p_mean': 0.4971, 'p_q01': 0.0004, 'p_q99': 0.9987, 'fit_seconds': 18.9}

## Gates

| scan | G1 calls | G1 5% rate | G1 | G2 0.5x | G2 1x | G2 2x | G2 | G3 mean calls | G3 z99 | G3 |
|---|---|---|---|---|---|---|---|---|---|---|
| P3 | 0 | 0.05004 | pass | 0/4 | 3/4 | 4/4 | pass | 32.4 | 10.5544 | FAIL |
| P4 | 0 | 0.0503 | pass | 0/4 | 3/4 | 4/4 | pass | 0.0 | 0.0 | pass |

G5 determinism: {'identical_excluding_timing': False, 'files': ['t3/utr_spores_quick.json', 'utr_agent/q6_final.json'], 'threads': [3, 6], 'differences': ['/utr/g3_model/n_iter: 190 vs 186'], 'n_differences': 1, 'passed': False}

## Scans

| scan | k | topology | n_testable | calls | verify pass | omnibus fail | dp fail | replicate pass | beyond G3 | full rule | WY calls | WY fold | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P3 | 3 | window(3, 49) | 1254400 | 176 | 127 | 0 | 49 | 171 | 32 | 32 | 175 | 0.783 | cpu |
| P4 | 4 | window(4, 8) | 620032 | 2 | 0 | 1 | 1 | 2 | 2 | 0 | 2 | 2.5314 | cpu |
| X4 | 4 | split((2,2), inner_w=1, gap_min=3, gap_max=None) | 264960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None | cpu |
| X6 | 6 | window(6, 49) R/Y | 15890700 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None | cpu |

## ATG positive control (P3)

ATG called at 37 of 48 adjacent triples; full rule at 32 of 48.

| frame (0 = in frame) | triples | called | full rule | median theta_diff |
|---|---|---|---|---|
| 0 | 16 | 5 | 0 | -1.1708 |
| 1 | 16 | 16 | 16 | -4.3012 |
| 2 | 16 | 16 | 16 | -4.1158 |

| p | frame | called | full | z | theta_diff | rep z | rep | WY log10 p | verify | P(high) with ATG | without | n with | lib2 z (post hoc own tertiles) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | True | True | -13.9641 | -3.5429 | -13.9605 | True | -2.0043 | True | 0.0337 | 0.5013 | 267 | -13.0288 |
| 1 | 1 | True | True | -16.4358 | -3.483 | -13.772 | True | -2.0043 | True | 0.0397 | 0.5029 | 378 | -12.4543 |
| 2 | 0 | True | False | -9.1649 | -1.3673 | -10.9365 | True | -2.0043 | True | 0.2484 | 0.5011 | 471 | -10.55 |
| 3 | 2 | True | True | -19.9556 | -4.5462 | -21.0616 | True | -2.0043 | True | 0.0124 | 0.5064 | 564 | -18.7879 |
| 4 | 1 | True | True | -21.1692 | -4.6171 | -21.2935 | True | -2.0043 | True | 0.0135 | 0.5069 | 593 | -18.9999 |
| 5 | 0 | True | False | -7.7077 | -1.1708 | -7.9482 | True | -2.0043 | True | 0.2685 | 0.5002 | 406 | -8.0624 |
| 6 | 2 | True | True | -20.7336 | -4.4806 | -21.1112 | True | -2.0043 | True | 0.0146 | 0.5072 | 616 | -19.1866 |
| 7 | 1 | True | True | -21.2983 | -5.0411 | -21.5919 | True | -2.0043 | True | 0.0082 | 0.5072 | 607 | -19.5303 |
| 8 | 0 | True | False | -8.0777 | -1.2007 | -7.7663 | True | -2.0043 | True | 0.3255 | 0.4996 | 424 | -7.6719 |
| 9 | 2 | True | True | -21.4751 | -5.2827 | -19.8526 | True | -2.0043 | True | 0.0066 | 0.5072 | 606 | -18.3055 |
| 10 | 1 | True | True | -19.154 | -4.1939 | -22.262 | True | -2.0043 | True | 0.0144 | 0.5074 | 626 | -19.9878 |
| 11 | 0 | True | False | -6.71 | -0.9996 | -8.3675 | True | -2.0043 | False | 0.3568 | 0.4991 | 412 | -8.2835 |
| 12 | 2 | True | True | -19.3948 | -4.2588 | -20.1327 | True | -2.0043 | True | 0.0158 | 0.5064 | 571 | -18.2243 |
| 13 | 1 | True | True | -21.3053 | -5.8783 | -21.2678 | True | -2.0043 | True | 0.0032 | 0.5076 | 622 | -20.1841 |
| 14 | 0 | True | False | -6.0504 | -0.8733 | -4.3907 | True | -1.7033 | True | 0.364 | 0.4992 | 467 | -4.4021 |
| 15 | 2 | True | True | -19.6955 | -4.5056 | -19.2522 | True | -2.0043 | True | 0.0124 | 0.5064 | 566 | -17.7275 |
| 16 | 1 | True | True | -20.1414 | -4.7242 | -19.5372 | True | -2.0043 | True | 0.0105 | 0.5065 | 569 | -17.4109 |
| 17 | 0 | False | False | None | None | None | None | None | None | 0.383 | 0.4987 | 423 | None |
| 18 | 2 | True | True | -17.7396 | -3.4439 | -18.9382 | True | -2.0043 | True | 0.0383 | 0.5048 | 496 | -17.3375 |
| 19 | 1 | True | True | -19.5746 | -4.0654 | -19.8476 | True | -2.0043 | True | 0.0219 | 0.506 | 549 | -19.1081 |
| 20 | 0 | False | False | None | None | None | None | None | None | 0.4639 | 0.4976 | 416 | None |
| 21 | 2 | True | True | -20.0302 | -4.465 | -19.4871 | True | -2.0043 | True | 0.0157 | 0.5054 | 511 | -17.8671 |
| 22 | 1 | True | True | -19.5683 | -4.3766 | -16.7939 | True | -2.0043 | True | 0.0131 | 0.5071 | 610 | -15.2399 |
| 23 | 0 | False | False | None | None | None | None | None | None | 0.4482 | 0.4978 | 415 | None |
| 24 | 2 | True | True | -20.7247 | -4.5711 | -19.3698 | True | -2.0043 | True | 0.0148 | 0.5059 | 539 | -17.3658 |
| 25 | 1 | True | True | -21.4834 | -5.0805 | -19.7651 | True | -2.0043 | True | 0.0082 | 0.5073 | 613 | -17.9916 |
| 26 | 0 | False | False | None | None | None | None | None | None | 0.4088 | 0.4984 | 433 | None |
| 27 | 2 | True | True | -20.9148 | -4.856 | -20.2471 | True | -2.0043 | True | 0.0104 | 0.5067 | 578 | -18.1508 |
| 28 | 1 | True | True | -19.9912 | -5.2971 | -18.4524 | True | -2.0043 | True | 0.005 | 0.5071 | 598 | -17.0671 |
| 29 | 0 | False | False | None | None | None | None | None | None | 0.4706 | 0.4975 | 493 | None |
| 30 | 2 | True | True | -19.3192 | -3.9728 | -19.5998 | True | -2.0043 | True | 0.0224 | 0.5065 | 580 | -17.8274 |
| 31 | 1 | True | True | -20.4683 | -4.6515 | -21.1016 | True | -2.0043 | True | 0.0106 | 0.508 | 659 | -19.9497 |
| 32 | 0 | False | False | None | None | None | None | None | None | 0.4615 | 0.4977 | 520 | None |
| 33 | 2 | True | True | -18.0782 | -3.8942 | -18.1479 | True | -2.0043 | True | 0.0187 | 0.5067 | 588 | -17.1961 |
| 34 | 1 | True | True | -17.974 | -4.2259 | -19.5266 | True | -2.0043 | True | 0.0118 | 0.5069 | 594 | -18.672 |
| 35 | 0 | False | False | None | None | None | None | None | None | 0.5092 | 0.4969 | 491 | None |
| 36 | 2 | True | True | -18.6764 | -3.8867 | -18.0771 | True | -2.0043 | True | 0.0254 | 0.5053 | 511 | -15.8047 |
| 37 | 1 | True | True | -17.5448 | -3.523 | -19.4997 | True | -2.0043 | True | 0.0258 | 0.507 | 620 | -17.3492 |
| 38 | 0 | False | False | None | None | None | None | None | None | 0.536 | 0.4964 | 500 | None |
| 39 | 2 | True | True | -17.0268 | -3.29 | -20.7923 | True | -2.0043 | True | 0.0379 | 0.5053 | 528 | -19.388 |
| 40 | 1 | True | True | -19.3826 | -4.1714 | -19.4979 | True | -2.0043 | True | 0.0176 | 0.5064 | 568 | -18.183 |
| 41 | 0 | False | False | None | None | None | None | None | None | 0.5638 | 0.496 | 486 | None |
| 42 | 2 | True | True | -16.9582 | -3.2175 | -18.2439 | True | -2.0043 | True | 0.0449 | 0.5046 | 490 | -16.7207 |
| 43 | 1 | True | True | -16.5461 | -3.1085 | -16.119 | True | -2.0043 | True | 0.051 | 0.5042 | 471 | -14.7829 |
| 44 | 0 | False | False | None | None | None | None | None | None | 0.5741 | 0.4958 | 486 | None |
| 45 | 2 | True | True | -12.4843 | -2.0678 | -14.0233 | True | -2.0043 | True | 0.1373 | 0.5021 | 408 | -13.5087 |
| 46 | 1 | True | True | -13.7082 | -3.0079 | -13.197 | True | -2.0043 | True | 0.0244 | 0.507 | 616 | -9.3636 |
| 47 | 0 | False | False | None | None | None | None | None | None | 0.6007 | 0.4952 | 546 | None |

## P3 grouping

calls 176 at 37 position sets; ATG calls 37; overlapping ATG 175; overlapping a stop only 1; full rule 32; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): [['0A 1T 2G', 37], ['0A 1T 2A', 26], ['0T 1T 2G', 21], ['0C 1T 2G', 20], ['0G 1T 2G', 19], ['0A 1G 2G', 17], ['0A 1T 2C', 14], ['0A 1A 2G', 12], ['0A 1T 2T', 7], ['0A 1C 2G', 2], ['0G 1T 2A', 1]]

Top letter patterns (full rule): [['0A 1T 2G', 32]]

Full-rule hits not overlapping an ATG (0):


Residual calls after removing every ATG/stop overlap (0):


## P4 grouping

calls 2 at 2 position sets; ATG calls 0; overlapping ATG 2; overlapping a stop only 0; full rule 0; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): [['0T 3A 4T 5G', 1], ['0A 3A 4T 5G', 1]]

Top letter patterns (full rule): []

Full-rule hits not overlapping an ATG (0):

P4 calls with replicate and library-2 technical z (lib1 thresholds; post hoc lib2 own tertiles):

- ['15T', '18A', '19T', '20G'] z 6.3672 theta_diff 3.7636 carried_by reversed rep z 3.2028 (pass True) verify False beyondG3 True full False WY -2.0043 lib2 z 0.0 / post hoc 4.136
- ['42A', '45A', '46T', '47G'] z -5.8873 theta_diff -2.9469 carried_by reversed rep z -3.9585 (pass True) verify False beyondG3 True full False WY -1.7033 lib2 z -1.0125 / post hoc -3.3356


Residual calls after removing every ATG/stop overlap (0):


## X4 grouping (EXPLORATORY)

calls 0 at 0 position sets; ATG calls 0; overlapping ATG 0; overlapping a stop only 0; full rule 0; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): []

Top letter patterns (full rule): []

Full-rule hits not overlapping an ATG (0):


Residual calls after removing every ATG/stop overlap (0):


## X6 grouping (EXPLORATORY)

calls 0 at 0 position sets; ATG calls 0; overlapping ATG 0; overlapping a stop only 0; full rule 0; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): []

Top letter patterns (full rule): []

Full-rule hits not overlapping an ATG (0):


Residual calls after removing every ATG/stop overlap (0):


## k = 4: start-codon context (P4)

ATG + one other site among P4 calls: [['-3T', 1], ['-3A', 1]]

... passing the full rule: []

Notation: -3T = T three nt upstream of the A; +4G = G immediately after the G.

## Arm 2: yeast spores

4390 segregants x 28220 markers (/home/oliver/code/HGSSE/validation/cache/yeast_full/export); tetrads 1171 sizes {'1': 22, '2': 24, '3': 180, '4': 945}; plates 50; clones {'threshold': 0.98, 'n_markers': 2000, 'n_clusters': 4390, 'n_removed': 0, 'max_cluster': 1}; thinning 0.3 -> 191 markers; cross tuples {'2': 16954, '3': 928226}.

k = 2 cross-chromosome inflation: {'real': {'n': 16954, 'lambda_median': 1.3527, 'rej_5pct': 0.09166, 'lambda_q95': 1.3341}, 'one_per_tetrad': {'M': 1171, 'n': 16954, 'lambda_median': 1.0045, 'rej_5pct': 0.04801, 'lambda_q95': 0.9965}, 'block_permuted_rep0': {'n': 16954, 'lambda_median': 1.0596, 'rej_5pct': 0.05208, 'lambda_q95': 1.0035}, 'confounded_rule': 'real lambda_median > 1.10', 'confounded': True}

| order | G1 calls (per rep) | G1 5% rate (per rep) | G1 | G2 0.5x | 1x | 2x | G2 | real calls | unflagged |
|---|---|---|---|---|---|---|---|---|---|
| 2 | [0, 0] | [0.05208, 0.04748] | pass | 0/4 | 3/4 | 4/4 | pass | 3 | 3 |
| 3 | [0, 0] | [0.0525, 0.047] | pass | 0/4 | 3/4 | 4/4 | pass | 0 | 0 |

theta_80 medians: [(2, 1.0, 0.3331), (3, 1.0, 0.7589)]; real k = 3 cross-chromosome 5% rate (sample): 0.0355

k = 2 calls (first 40):

- chr [6, 10] pos [16931, 26108] freq [0.582, 0.502] z 18.72 log10 p_bonf -73.15 flags []
- chr [6, 10] pos [16931, 83220] freq [0.582, 0.503] z 11.15 log10 p_bonf -23.85 flags []
- chr [6, 10] pos [16931, 152577] freq [0.582, 0.505] z 6.5 log10 p_bonf -5.84 flags []
k = 3 calls (first 40):


POST HOC: one spore per tetrad (added after seeing the k = 2 inflation): M = 1171; k = 2 calls 2 (depleted 0, unflagged 2); k = 3 calls 0 (depleted 0, unflagged 0)

- k = 2: chr [6, 10] pos [16931, 26108] z 10.46 log10 p_bonf -20.42 flags []
- k = 2: chr [6, 10] pos [16931, 83220] z 5.62 log10 p_bonf -3.41 flags []

Distorted markers (freq outside [0.4, 0.6]): 0: []

## Run

{'threads': 6, 'device_requested': 'auto', 'n_scans': 76, 'n_cuda_scans': 0, 'n_cuda_permutation_scans': 0, 'device_reasons': {'cpu: contrast with a histogram is CPU-only': 8, 'cpu: scan too small for GPU (1.25e+06 candidates < 4e+06)': 18, 'cpu: scan too small for GPU (6.2e+05 candidates < 4e+06)': 18, 'cpu: scan too small for GPU (1.81e+04 candidates < 1e+07)': 16, 'cpu: scan too small for GPU (1.14e+06 candidates < 4e+06)': 16}, 'hgsse_file': '/home/oliver/code/HGSSE/python/hgsse/__init__.py', 'hgsse_version': '0.1.0', 'commit': '8328280', 'scan_seconds': 50.5, 'gpu_lock_wait_seconds': 0.0, 'total_seconds': 80.0}

## Notes (written after the results)

- G3 fails at P3: labels simulated from the all-pairs logistic model give ~30 exact-Bonferroni k = 3 calls per scan. Likely cause (not tested): the fitted pair terms absorb the ATG effect (AT, TG) and the logistic link is not collapsible, so the marginal 3-site tables of the simulated labels carry 3-way contrast terms. The z99 cut (rule 4) is therefore the binding filter at k = 3; the non-ATG residual calls all fall below it.
- ATG by frame: out-of-frame upstream ATGs (frames 1, 2) are called at every position with theta_diff about -4; in-frame ATGs (frame 0) are called only at p <= 29 with smaller effects and not within ~20 nt of the reporter start, consistent with in-frame starts near the CDS giving an N-terminal extension rather than a uORF.
- k = 4: the only full-rule terms are a T at -3 relative to an upstream ATG (positive z: the ATG penalty is weaker with T at -3, i.e. a poor Kozak context); one -3A term has the opposite sign but fails verify. They reproduce in replicate B and in library 2 with its own tertiles (post hoc).
- Spore arm: cross-chromosome k = 2 lambda 1.35 is explained by tetrad (sibling) structure (1.00 with one spore per tetrad). The strongest k = 2 calls are a POSITIVE association of chr VI ~17 kb with chr X 26-180 kb that persists with one spore per tetrad; a positive cross-chromosome association looks like a marker placement or rearrangement issue rather than lethality (not checked). No depleted combination survives one spore per tetrad.

## What was not checked

- Library 2 is the same constructs re-measured; its use is descriptive (technical), not an independent replicate.
- No model of uORF length or downstream in-frame stop codons (k > 4) was tested; ATG effects are pooled over stop context.
- Near-cognate starts (CTG, GTG, ACG, ...) were not singled out; they remain in the residual list.
- The G3 null includes only pairwise terms; residual k = 4 calls can come from real k = 3 effects combined non-linearly (e.g. ATG strength x context), which G3 does not model.
- verify reuses the discovery samples (not held out); replicate B is the held-out check.
- Exploratory scans (X4 stem, X6 R/Y) have no G2/G3 gates; their calls are not findings.
- Spore arm: coordinates of selection / mating loci are approximate and from memory; no replication half was used; tetrad (sibling) structure is kept in the primary scan (one-per-tetrad only for the k = 2 inflation check).
- Spore arm: within-chromosome tuples (linkage, crossover interference) were excluded, not analysed.
