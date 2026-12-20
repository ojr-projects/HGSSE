# utr_spores

**ATG positive control: recovered at 36 of 48 adjacent position triples under the full hit rule (42 of 48 called in discovery); non-ATG hits passing the full rule: 0 at k = 3, 0 at k = 4 (total 0); k = 4 start-codon context passing the full rule: 5 x -3T with ATG (these contain an ATG, so they are not counted as non-ATG); arm-1 gates failed: G3 at P3, G5 (/utr/g3_model/n_iter: 190 vs 186); spore arm (structure-confounded by the pre-fixed lambda rule, not findings): 11 cross-chromosome k = 2 and 0 k = 3 Bonferroni calls (10 / 0 not near a flagged locus); spore gates failed: spore G2 k = 3.**

## Arm 1: data layout

- lib1_GSM3130435: 326033 rows, UTR lengths {'50': 326033}, 14 fraction columns, read column `total_reads` quantiles [5.0, 192.0, 453.0, 890.0, 1488.0, 2161.0, 12126.0], rl quantiles [0.0, 3.852, 5.082, 7.09, 7.807, 8.159, 13.0]; header `, utr, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, total_reads, total, r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, rl`
- lib2_GSM3130436: 351575 rows, UTR lengths {'59': 351575}, 12 fraction columns, read column `total` quantiles [2.0, 15.0, 78.0, 184.0, 328.0, 492.0, 2802.0], rl quantiles [0.0, 3.276, 4.628, 6.067, 6.771, 7.166, 12.0]; header `, utr, 00, 01, 02, 03, 04, 05, 06, 07, 08, 09, 010, 011, total, r_00, r_01, r_02, r_03, r_04, r_05, r_06, r_07, r_08, r_09, r_010, r_011, rl`
- library 2 suffix: {'ATGGGCGAA': 351575}; constructs shared: 323231; rl Pearson 0.9232, Spearman 0.8899 on 282472 shared filtered constructs: same plasmid library measured twice (technical replicate); the independent replicate is a random half of library-1 constructs.

Design: library 1 total_reads >= 200 (292043 constructs); low = rl <= 5.8484, high = rl > 7.6207; discovery A M = 97327 (high 48612), replicate B M = 97369 (high 48736); library-2 technical measurement of B: M = 47693 (high 1080); post hoc with library 2's own tertiles: {'q1': 5.3373, 'q2': 6.5688, 'M': 78946, 'n_high': 36463}.

## Planning (tuner)

| scan | topology | candidates | testable frac | n_testable est | z thr | eps detectable |
|---|---|---|---|---|---|---|
| P3 | window(3, 49) | 1254400 | 1.0 | 1254400 | 5.4915 | 0.0176 |
| P4 | window(4, 8) | 620032 | 1.0 | 620032 | 5.3657 | 0.0172 |
| X4 | split((2,2), inner_w=1, gap_min=3, gap_max=None) | 264960 | 1.0 | 264960 | 5.2101 | 0.0167 |

X6 (R/Y, k = 6) choice: W = 49 (largest W with 3 x count / throughput <= 120 s and power check passed); table [{'W': 5, 'candidates': 45, 'est_seconds': 0.0, 'underpowered': False, 'affordable': True}, {'W': 8, 'candidates': 2380, 'est_seconds': 0.0, 'underpowered': False, 'affordable': True}, {'W': 12, 'candidates': 31020, 'est_seconds': 0.1, 'underpowered': False, 'affordable': True}, {'W': 16, 'candidates': 156520, 'est_seconds': 0.7, 'underpowered': False, 'affordable': True}, {'W': 24, 'candidates': 1239700, 'est_seconds': 5.5, 'underpowered': False, 'affordable': True}, {'W': 49, 'candidates': 15890700, 'est_seconds': 70.5, 'underpowered': False, 'affordable': True}]

G3 model: {'converged': True, 'n_iter': 90, 'train_logloss': 0.3649, 'p_mean': 0.4995, 'p_q01': 0.0031, 'p_q99': 0.99, 'fit_seconds': 28.0}

## Gates

| scan | G1 calls | G1 5% rate | G1 | G2 0.5x | G2 1x | G2 2x | G2 | G3 mean calls | G3 z99 | G3 |
|---|---|---|---|---|---|---|---|---|---|---|
| P3 | 0 | 0.05041 | pass | 0/8 | 6/8 | 8/8 | pass | 29.85 | 9.7432 | FAIL |
| P4 | 0 | 0.05028 | pass | 0/8 | 7/8 | 8/8 | pass | 0.0 | 5.4661 | pass |

G5 determinism: {'identical_excluding_timing': False, 'files': ['t3/utr_spores_quick.json', 'utr_agent/q6_final.json'], 'threads': [3, 6], 'differences': ['/utr/g3_model/n_iter: 190 vs 186'], 'n_differences': 1, 'passed': False}

## Scans

| scan | k | topology | n_testable | calls | verify pass | omnibus fail | dp fail | replicate pass | beyond G3 | full rule | WY calls | WY fold | device |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P3 | 3 | window(3, 49) | 1254400 | 377 | 222 | 0 | 155 | 369 | 179 | 141 | 378 | 1.1471 | cpu |
| P4 | 4 | window(4, 8) | 620032 | 8 | 5 | 1 | 2 | 8 | 8 | 5 | 9 | 1.282 | cpu |
| X4 | 4 | split((2,2), inner_w=1, gap_min=3, gap_max=None) | 264960 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None | cpu |
| X6 | 6 | window(6, 49) R/Y | 15890700 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | None | None | cpu |

## ATG positive control (P3)

ATG called at 42 of 48 adjacent triples; full rule at 36 of 48.

| frame (0 = in frame) | triples | called | full rule | median theta_diff |
|---|---|---|---|---|
| 0 | 16 | 10 | 4 | -0.6854 |
| 1 | 16 | 16 | 16 | -4.4436 |
| 2 | 16 | 16 | 16 | -4.134 |

| p | frame | called | full | z | theta_diff | rep z | rep | WY log10 p | verify | P(high) with ATG | without | n with | lib2 z (post hoc own tertiles) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 2 | True | True | -24.6133 | -3.5731 | -24.6943 | True | -3.0004 | True | 0.0321 | 0.5034 | 810 | -21.1893 |
| 1 | 1 | True | True | -28.1801 | -3.3198 | -25.1922 | True | -3.0004 | True | 0.0428 | 0.5051 | 1191 | -22.1406 |
| 2 | 0 | True | True | -16.487 | -1.3713 | -18.953 | True | -3.0004 | True | 0.2525 | 0.5033 | 1485 | -18.0494 |
| 3 | 2 | True | True | -36.6031 | -4.6745 | -37.7976 | True | -3.0004 | True | 0.0113 | 0.509 | 1862 | -33.054 |
| 4 | 1 | True | True | -37.1275 | -4.7485 | -36.1379 | True | -3.0004 | True | 0.0103 | 0.5095 | 1948 | -32.5586 |
| 5 | 0 | True | True | -15.0534 | -1.2482 | -14.0549 | True | -3.0004 | True | 0.2805 | 0.5027 | 1408 | -14.1436 |
| 6 | 2 | True | True | -36.2745 | -4.6484 | -36.8078 | True | -3.0004 | True | 0.0109 | 0.5093 | 1925 | -33.3807 |
| 7 | 1 | True | True | -36.5088 | -4.6102 | -37.7023 | True | -3.0004 | True | 0.011 | 0.5097 | 2001 | -33.7091 |
| 8 | 0 | True | True | -13.4684 | -1.1186 | -13.1014 | True | -3.0004 | True | 0.3254 | 0.5019 | 1349 | -12.7485 |
| 9 | 2 | True | True | -38.3469 | -5.3202 | -37.2432 | True | -3.0004 | True | 0.0063 | 0.5094 | 1919 | -33.7683 |
| 10 | 1 | True | True | -36.9052 | -4.8239 | -38.2659 | True | -3.0004 | True | 0.009 | 0.5098 | 1999 | -34.4708 |
| 11 | 0 | True | True | -11.2818 | -0.9147 | -13.5862 | True | -3.0004 | True | 0.3542 | 0.5017 | 1468 | -13.3859 |
| 12 | 2 | True | True | -35.7804 | -4.3956 | -36.7584 | True | -3.0004 | True | 0.0145 | 0.5089 | 1857 | -33.2658 |
| 13 | 1 | True | True | -36.9367 | -4.7813 | -38.659 | True | -3.0004 | True | 0.0096 | 0.5097 | 1986 | -36.0647 |
| 14 | 0 | True | False | -8.7862 | -0.7129 | -9.4652 | True | -3.0004 | True | 0.389 | 0.5011 | 1401 | -8.8607 |
| 15 | 2 | True | True | -35.4624 | -4.4304 | -35.1939 | True | -3.0004 | True | 0.0138 | 0.5087 | 1807 | -31.7241 |
| 16 | 1 | True | True | -35.9415 | -4.7473 | -36.1435 | True | -3.0004 | True | 0.0097 | 0.509 | 1850 | -32.0537 |
| 17 | 0 | True | False | -8.1345 | -0.6578 | -8.5081 | True | -3.0004 | True | 0.4066 | 0.5008 | 1397 | -7.2627 |
| 18 | 2 | True | True | -32.7564 | -3.6715 | -32.7919 | True | -3.0004 | True | 0.0292 | 0.5077 | 1677 | -29.1341 |
| 19 | 1 | True | True | -35.4108 | -4.28 | -34.7452 | True | -3.0004 | True | 0.0175 | 0.5081 | 1719 | -32.2158 |
| 20 | 0 | True | False | -7.1378 | -0.5796 | -7.4575 | True | -3.0004 | True | 0.4318 | 0.5004 | 1357 | -7.0111 |
| 21 | 2 | True | True | -35.6894 | -4.285 | -34.668 | True | -3.0004 | True | 0.0181 | 0.5081 | 1717 | -31.0067 |
| 22 | 1 | True | True | -35.647 | -4.5112 | -33.8433 | True | -3.0004 | True | 0.0124 | 0.5089 | 1850 | -30.7871 |
| 23 | 0 | True | False | -6.2363 | -0.4991 | -8.7228 | True | -3.0004 | True | 0.4451 | 0.5003 | 1449 | -8.7769 |
| 24 | 2 | True | True | -36.7576 | -4.3989 | -35.6034 | True | -3.0004 | True | 0.0166 | 0.5086 | 1802 | -32.1966 |
| 25 | 1 | True | True | -36.1399 | -4.5857 | -35.4854 | True | -3.0004 | True | 0.0111 | 0.5096 | 1979 | -31.9902 |
| 26 | 0 | True | False | -7.6893 | -0.6129 | -8.2924 | True | -3.0004 | True | 0.4126 | 0.5008 | 1498 | -7.7355 |
| 27 | 2 | True | True | -35.3229 | -4.0111 | -35.4559 | True | -3.0004 | True | 0.0218 | 0.5091 | 1925 | -32.0837 |
| 28 | 1 | True | True | -34.1355 | -4.376 | -35.5747 | True | -3.0004 | True | 0.0121 | 0.5092 | 1902 | -32.5542 |
| 29 | 0 | True | False | -7.0052 | -0.5519 | -6.3554 | True | -3.0004 | False | 0.4587 | 0.5001 | 1585 | -5.5513 |
| 30 | 2 | True | True | -34.9849 | -4.2568 | -35.055 | True | -3.0004 | True | 0.0161 | 0.5089 | 1861 | -31.6261 |
| 31 | 1 | True | True | -35.6436 | -4.5566 | -36.3764 | True | -3.0004 | True | 0.0109 | 0.5098 | 2010 | -33.7032 |
| 32 | 0 | False | False | None | None | None | None | None | None | 0.4915 | 0.4996 | 1650 | None |
| 33 | 2 | True | True | -33.988 | -3.9911 | -33.1909 | True | -3.0004 | True | 0.0196 | 0.5089 | 1884 | -30.6071 |
| 34 | 1 | True | True | -33.9343 | -4.0928 | -32.8441 | True | -3.0004 | True | 0.016 | 0.5096 | 2003 | -30.4689 |
| 35 | 0 | False | False | None | None | None | None | None | None | 0.5313 | 0.4989 | 1611 | None |
| 36 | 2 | True | True | -33.7271 | -3.8478 | -32.5506 | True | -3.0004 | True | 0.0264 | 0.5079 | 1705 | -28.977 |
| 37 | 1 | True | True | -33.8704 | -3.9759 | -34.8854 | True | -3.0004 | True | 0.0188 | 0.5094 | 1970 | -31.4901 |
| 38 | 0 | False | False | None | None | None | None | None | None | 0.5507 | 0.4986 | 1558 | None |
| 39 | 2 | True | True | -31.8467 | -3.4901 | -33.691 | True | -3.0004 | True | 0.0337 | 0.5077 | 1691 | -31.6116 |
| 40 | 1 | True | True | -33.6144 | -3.8008 | -33.8831 | True | -3.0004 | True | 0.0238 | 0.5089 | 1888 | -31.5717 |
| 41 | 0 | False | False | None | None | None | None | None | None | 0.5569 | 0.4985 | 1616 | None |
| 42 | 2 | True | True | -31.1158 | -3.2372 | -32.2772 | True | -3.0004 | True | 0.0458 | 0.5072 | 1636 | -28.8335 |
| 43 | 1 | True | True | -28.6574 | -3.0211 | -29.1392 | True | -3.0004 | True | 0.0476 | 0.5069 | 1575 | -27.0891 |
| 44 | 0 | False | False | None | None | None | None | None | None | 0.5736 | 0.4983 | 1576 | None |
| 45 | 2 | True | True | -23.5721 | -2.1701 | -24.486 | True | -3.0004 | True | 0.1282 | 0.5047 | 1349 | -22.6153 |
| 46 | 1 | True | True | -23.5609 | -2.9621 | -23.7432 | True | -3.0004 | True | 0.0227 | 0.5094 | 1983 | -17.7171 |
| 47 | 0 | False | False | None | None | None | None | None | None | 0.6002 | 0.4978 | 1616 | None |

## P3 grouping

calls 377 at 44 position sets; ATG calls 42; overlapping ATG 339; overlapping a stop only 30; full rule 141; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): [['0A 1T 2G', 42], ['0T 1T 2G', 34], ['0C 1T 2G', 34], ['0A 1T 2A', 33], ['0A 1T 2T', 33], ['0A 1G 2G', 32], ['0G 1T 2G', 31], ['0A 1A 2G', 31], ['0A 1C 2G', 29], ['0A 1T 2C', 28], ['0G 1T 2A', 13], ['0T 1G 2G', 11], ['0T 1T 2A', 8], ['0A 1G 2A', 6], ['0C 1T 2C', 2]]

Top letter patterns (full rule): [['0A 1T 2G', 36], ['0A 1T 2A', 28], ['0T 1T 2G', 26], ['0G 1T 2G', 25], ['0C 1T 2G', 16], ['0A 1T 2C', 6], ['0A 1T 2T', 4]]

Full-rule hits not overlapping an ATG (0):


Residual calls after removing every ATG/stop overlap (8):

- ['1C', '2T', '3T'] z -6.5466 verify True (omnibus True) rep False (z -2.2468) beyondG3 False full False
- ['31C', '32T', '33C'] z -6.0804 verify False (omnibus True) rep True (z -4.4959) beyondG3 False full False
- ['7C', '8T', '9C'] z -6.079 verify False (omnibus True) rep True (z -5.1524) beyondG3 False full False
- ['6G', '7T', '8T'] z -5.7211 verify True (omnibus True) rep True (z -3.9251) beyondG3 False full False
- ['9A', '10C', '11A'] z -5.6757 verify False (omnibus True) rep False (z -2.1383) beyondG3 False full False
- ['27T', '28T', '29T'] z -5.6706 verify True (omnibus True) rep False (z -3.3097) beyondG3 False full False
- ['25T', '26T', '27T'] z -5.6209 verify False (omnibus True) rep True (z -4.7066) beyondG3 False full False
- ['37G', '38C', '39G'] z -5.5759 verify False (omnibus True) rep False (z -3.3521) beyondG3 False full False

## P4 grouping

calls 8 at 7 position sets; ATG calls 0; overlapping ATG 8; overlapping a stop only 0; full rule 5; full rule and not overlapping ATG: 0.

Top letter patterns (all calls): [['0T 3A 4T 5G', 7], ['0A 3A 4T 5G', 1]]

Top letter patterns (full rule): [['0T 3A 4T 5G', 5]]

Full-rule hits not overlapping an ATG (0):

P4 calls with replicate and library-2 technical z (lib1 thresholds; post hoc lib2 own tertiles):

- ['42A', '45A', '46T', '47G'] z -7.6487 theta_diff -1.9413 carried_by reversed rep z -7.7874 (pass True) verify False beyondG3 True full False WY -3.0004 lib2 z -0.4271 / post hoc -7.0864
- ['15T', '18A', '19T', '20G'] z 7.4351 theta_diff 2.4994 carried_by reversed rep z 7.3588 (pass True) verify True beyondG3 True full True WY -3.0004 lib2 z 0.0 / post hoc 7.3491
- ['42T', '45A', '46T', '47G'] z 7.3903 theta_diff 1.713 carried_by reversed rep z 8.3469 (pass True) verify True beyondG3 True full True WY -3.0004 lib2 z 0.8564 / post hoc 7.9833
- ['12T', '15A', '16T', '17G'] z 6.5022 theta_diff 2.9932 carried_by reversed rep z 6.3588 (pass True) verify True beyondG3 True full True WY -3.0004 lib2 z 1.4685 / post hoc 3.8267
- ['3T', '6A', '7T', '8G'] z 6.0812 theta_diff 3.039 carried_by reversed rep z 5.4952 (pass True) verify True beyondG3 True full True WY -3.0004 lib2 z -0.3956 / post hoc 4.2394
- ['36T', '39A', '40T', '41G'] z 5.7714 theta_diff 1.8436 carried_by reversed rep z 4.0665 (pass True) verify False beyondG3 True full False WY -2.0973 lib2 z -1.3013 / post hoc 3.8879
- ['9T', '12A', '13T', '14G'] z 5.6782 theta_diff 2.4439 carried_by reversed rep z 5.7235 (pass True) verify False beyondG3 True full False WY -2.0004 lib2 z -0.538 / post hoc 4.8941
- ['4T', '7A', '8T', '9G'] z 5.4697 theta_diff 2.5645 carried_by reversed rep z 4.9768 (pass True) verify True beyondG3 True full True WY -1.5691 lib2 z 0.5967 / post hoc 3.9207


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

ATG + one other site among P4 calls: [['-3T', 7], ['-3A', 1]]

... passing the full rule: [['-3T', 5]]

Notation: -3T = T three nt upstream of the A; +4G = G immediately after the G.

## Arm 2: yeast spores

4390 segregants x 28220 markers (/home/oliver/code/HGSSE/validation/cache/yeast_full/export); tetrads 1171 sizes {'1': 22, '2': 24, '3': 180, '4': 945}; plates 50; clones {'threshold': 0.98, 'n_markers': 2000, 'n_clusters': 4390, 'n_removed': 0, 'max_cluster': 1}; thinning 0.5 -> 302 markers; cross tuples {'2': 42355, '3': 3661276}.

k = 2 cross-chromosome inflation: {'real': {'n': 42355, 'lambda_median': 1.3508, 'rej_5pct': 0.09007, 'lambda_q95': 1.3348}, 'one_per_tetrad': {'M': 1171, 'n': 42355, 'lambda_median': 1.0013, 'rej_5pct': 0.04696, 'lambda_q95': 0.9823}, 'block_permuted_rep0': {'n': 42355, 'lambda_median': 1.0561, 'rej_5pct': 0.05102, 'lambda_q95': 1.002}, 'confounded_rule': 'real lambda_median > 1.10', 'confounded': True}

| order | G1 calls (per rep) | G1 5% rate (per rep) | G1 | G2 0.5x | 1x | 2x | G2 | real calls | unflagged |
|---|---|---|---|---|---|---|---|---|---|
| 2 | [0, 0, 0, 0, 0] | [0.05102, 0.04939, 0.05154, 0.04741, 0.0547] | pass | 0/8 | 7/8 | 8/8 | pass | 11 | 10 |
| 3 | [0, 0, 0, 1, 0] | [0.0506, 0.0522, 0.046, 0.0516, 0.0536] | pass | 0/8 | 4/8 | 8/8 | FAIL | 0 | 0 |

theta_80 medians: [(2, 1.0, 0.3442), (3, 1.0, 0.7874)]; real k = 3 cross-chromosome 5% rate (sample): 0.037

k = 2 calls (first 40):

- chr [6, 10] pos [16931, 26108] freq [0.582, 0.502] z 18.72 log10 p_bonf -72.75 flags []
- chr [6, 10] pos [16931, 62571] freq [0.582, 0.502] z 14.34 log10 p_bonf -41.16 flags []
- chr [6, 10] pos [16931, 96721] freq [0.582, 0.505] z 10.05 log10 p_bonf -18.31 flags []
- chr [6, 10] pos [16931, 146902] freq [0.582, 0.504] z 6.9 log10 p_bonf -6.63 flags []
- chr [4, 16] pos [431267, 540311] freq [0.495, 0.5] z -5.86 log10 p_bonf -3.7 flags []
- chr [7, 10] pos [529282, 464252] freq [0.497, 0.505] z -5.34 log10 p_bonf -2.35 flags []
- chr [4, 8] pos [431267, 144393] freq [0.495, 0.504] z -5.25 log10 p_bonf -2.13 flags []
- chr [4, 16] pos [397927, 540311] freq [0.497, 0.5] z -5.07 log10 p_bonf -1.78 flags []
- chr [4, 5] pos [1171430, 159624] freq [0.5, 0.497] z -5.04 log10 p_bonf -1.64 flags ['URA3']
- chr [6, 15] pos [248124, 485031] freq [0.496, 0.5] z -4.95 log10 p_bonf -1.5 flags []
- chr [6, 10] pos [16931, 179618] freq [0.582, 0.502] z 4.95 log10 p_bonf -1.46 flags []
k = 3 calls (first 40):


POST HOC: one spore per tetrad (added after seeing the k = 2 inflation): M = 1171; k = 2 calls 3 (depleted 0, unflagged 3); k = 3 calls 0 (depleted 0, unflagged 0)

- k = 2: chr [6, 10] pos [16931, 26108] z 10.46 log10 p_bonf -20.02 flags []
- k = 2: chr [6, 10] pos [16931, 62571] z 7.43 log10 p_bonf -8.21 flags []
- k = 2: chr [6, 10] pos [16931, 96721] z 5.05 log10 p_bonf -1.6 flags []

Distorted markers (freq outside [0.4, 0.6]): 0: []

## Run

{'threads': 6, 'device_requested': 'auto', 'n_scans': 160, 'n_cuda_scans': 31, 'n_cuda_permutation_scans': 0, 'device_reasons': {'cpu: contrast with a histogram is CPU-only': 8, 'cpu: scan too small for GPU (1.25e+06 candidates < 4e+06)': 45, 'cpu: scan too small for GPU (6.2e+05 candidates < 4e+06)': 45, 'cpu: scan too small for GPU (4.55e+04 candidates < 1e+07)': 31, 'cuda: large scan (4.55e+06 candidates >= 4e+06): GPU expected faster': 31}, 'hgsse_file': '/home/oliver/code/HGSSE/python/hgsse/__init__.py', 'hgsse_version': '0.1.0', 'commit': '8328280', 'scan_seconds': 417.6, 'gpu_lock_wait_seconds': 0.0, 'total_seconds': 465.6}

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
