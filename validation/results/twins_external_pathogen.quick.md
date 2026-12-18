# External pathogen & DMS validation of twin MAF-tolerance widening (quick)

- Commit: `6be8702`
- Seed: `20261219`, `maf_tol = 0.1`, testable threshold `eff >= 0.05`
- Survey sets: `4`, initial calibration sets: `10`, confirmation sets: `16` (from set index `100000`)
- Total wall time: `44.55 s`

## 1. Datasets, encodings, MAF spectrum, and duplicates

| Dataset | M | L | min_maf | Valid cols (share) | MAF min / q25 / med / q75 / max | Dup share (unique) | Notes |
|---|---:|---:|---:|---:|---|---|---|
| `sarscov2_rbd_nt` | 5123 | 669 | 0.010 | 60 (0.090) | 0.016 / 0.095 / 0.135 / 0.186 / 0.477 | 0.869 (672) | n_clades=56, n_lineages=463 |
| `sarscov2_rbd_aa` | 5123 | 223 | 0.010 | 44 (0.197) | 0.020 / 0.103 / 0.147 / 0.220 / 0.489 | 0.919 (415) | n_clades=56, n_lineages=463 |
| `sarscov2_orf8_nt` | 5123 | 366 | 0.010 | 5 (0.014) | 0.013 / 0.015 / 0.017 / 0.019 / 0.045 | 0.954 (236) | n_clades=56, n_lineages=463 |
| `sarscov2_rbd_nt_phylo_rep1` | 3049 | 669 | 0.010 | 59 (0.088) | 0.010 / 0.017 / 0.029 / 0.099 / 0.477 | 0.517 (1474) | rbd_rate_ratio=1.630, n_tips=3049 |
| `sarscov2_rbd_aa_phylo_rep1` | 3049 | 223 | 0.010 | 50 (0.224) | 0.010 / 0.015 / 0.051 / 0.104 / 0.441 | 0.686 (957) | rbd_rate_ratio=1.630, n_tips=3049 |
| `starr_rbd_lib1` | 98569 | 201 | 0.005 | 186 (0.925) | 0.005 / 0.009 / 0.014 / 0.018 / 0.042 | 0.381 (61041) | dispersion=0.918 |
| `starr_rbd_lib2` | 96512 | 201 | 0.005 | 186 (0.925) | 0.005 / 0.009 / 0.014 / 0.018 / 0.040 | 0.389 (58998) | dispersion=0.928 |
| `starr_rbd_bin4` | 88629 | 201 | 0.005 | 184 (0.915) | 0.005 / 0.009 / 0.014 / 0.018 / 0.041 | 0.382 (54734) | dispersion=0.936 |
| `pf7_csp_aa` | 11260 | 121 | 0.010 | 18 (0.149) | 0.012 / 0.073 / 0.137 / 0.223 / 0.434 | 0.981 (214) | n_populations=11 |
| `pf7_csp_nt` | 11260 | 366 | 0.010 | 25 (0.068) | 0.012 / 0.042 / 0.087 / 0.175 / 0.434 | 0.978 (243) | n_populations=11 |
| `pf7_pfcrt_aa` | 12389 | 424 | 0.010 | 17 (0.040) | 0.010 / 0.029 / 0.060 / 0.430 / 0.467 | 0.992 (94) | n_populations=10 |
| `pf7_pfcrt_nt` | 12389 | 1275 | 0.010 | 21 (0.016) | 0.010 / 0.025 / 0.038 / 0.414 / 0.467 | 0.987 (156) | n_populations=10 |
| `mtb_rpoB` | 15228 | 1172 | 0.001 | 36 (0.031) | 0.001 / 0.002 / 0.003 / 0.010 / 0.439 | 0.951 (741) | n_lineages=10, n_sites=14 |
| `mtb_katG` | 15228 | 740 | 0.001 | 11 (0.015) | 0.001 / 0.001 / 0.002 / 0.003 / 0.440 | 0.964 (545) | n_lineages=10, n_sites=14 |
| `mtb_katG_maf0.005` | 15228 | 740 | 0.005 | 2 (0.003) | 0.412 / 0.419 / 0.426 / 0.433 / 0.440 | 0.964 (545) | n_lineages=10, n_sites=14 |

## 2. Null constructions and limits

| Design | Data type | Null type | Gated | Limits |
|---|---|---|---|---|
| `sarscov2_rbd_nt_perm_global` | viral_nt | global_perm | yes | destroys phylogeny and epistasis; preserves per-site marginal counts |
| `sarscov2_rbd_nt_perm_clade` | viral_nt | within_group_perm | yes | preserves clade structure (stratified test); residual intra-clade tree correlation removed |
| `sarscov2_rbd_nt_phylo` | viral_nt_phylo | phylo_sim | yes | sites independent given Nextstrain tree & GTR+G4{1.0} (scale 6.0x matched to real valid cols); lacks recombination & branch-heterotachy |
| `sarscov2_rbd_nt_real` | viral_nt | real | no | real data: phylogeny and epistasis present (not gated) |
| `sarscov2_rbd_aa_perm_global` | viral_aa | global_perm | yes | destroys phylogeny and epistasis; preserves per-site marginal counts |
| `sarscov2_rbd_aa_perm_clade` | viral_aa | within_group_perm | yes | preserves clade structure (stratified test); residual intra-clade tree correlation removed |
| `sarscov2_rbd_aa_phylo` | viral_aa_phylo | phylo_sim | yes | sites independent given Nextstrain tree & LG+G4{1.0} (scale 12.0x matched to real valid cols) |
| `sarscov2_rbd_aa_real` | viral_aa | real | no | real data: phylogeny and epistasis present (not gated) |
| `sarscov2_orf8_nt_perm_global` | viral_nt | global_perm | yes | destroys phylogeny and epistasis; preserves per-site marginal counts |
| `sarscov2_orf8_nt_real` | viral_nt | real | no | real data: not gated |
| `starr_rbd_lib1` | dms_unselected | unselected_lib | yes | near-null: slight mutation-count overdispersion and PCR/library synthesis bias possible |
| `starr_rbd_lib2` | dms_unselected | unselected_lib | yes | independent replicate near-null: slight mutation-count overdispersion possible |
| `starr_rbd_lib1_perm` | dms_unselected | global_perm | yes | exact site-independence null keeping lib1 marginal MAFs |
| `starr_rbd_bin4_real` | dms_selected | real | no | selected bin: real epistatic/additive selection present (not gated) |
| `pf7_csp_aa_perm_global` | pathogen_aa | global_perm | yes | removes LD and population structure; preserves marginal allele counts |
| `pf7_csp_aa_perm_pop` | pathogen_aa | within_group_perm | yes | preserves Population allele frequencies (stratified test); removes within-pop LD |
| `pf7_csp_aa_real` | pathogen_aa | real | no | real data: population structure, LD, and selection present (not gated) |
| `pf7_csp_nt_perm_global` | pathogen_nt | global_perm | yes | removes LD and population structure; preserves marginal allele counts |
| `pf7_csp_nt_perm_pop` | pathogen_nt | within_group_perm | yes | preserves Population allele frequencies (stratified test); removes within-pop LD |
| `pf7_csp_nt_real` | pathogen_nt | real | no | real data: population structure, LD, and selection present (not gated) |
| `pf7_pfcrt_aa_perm_global` | pathogen_aa | global_perm | yes | removes LD and population structure; preserves marginal allele counts |
| `pf7_pfcrt_aa_perm_pop` | pathogen_aa | within_group_perm | yes | preserves Population allele frequencies (stratified test); removes within-pop LD |
| `pf7_pfcrt_aa_real` | pathogen_aa | real | no | real data: population structure, LD, and selection present (not gated) |
| `pf7_pfcrt_nt_perm_global` | pathogen_nt | global_perm | yes | removes LD and population structure; preserves marginal allele counts |
| `pf7_pfcrt_nt_real` | pathogen_nt | real | no | real data: not gated |
| `mtb_rpoB_perm_global` | bacteria_bin | global_perm | yes | removes clonal lineage structure and co-selection; preserves marginal counts |
| `mtb_rpoB_perm_lineage` | bacteria_bin | within_group_perm | yes | preserves Mykrobe lineage structure (stratified test); removes sub-lineage clonality |
| `mtb_rpoB_perm_site` | bacteria_bin | within_group_perm | yes | preserves collection SITEID structure (stratified test); removes within-site clonality |
| `mtb_rpoB_real` | bacteria_bin | real | no | real data: clonal structure and compensatory epistasis present (not gated) |
| `mtb_katG_perm_global` | bacteria_bin | global_perm | yes | removes clonal lineage structure; preserves marginal counts |
| `mtb_katG_perm_lineage` | bacteria_bin | within_group_perm | yes | preserves Mykrobe lineage structure (stratified test); removes sub-lineage clonality |
| `mtb_katG_real` | bacteria_bin | real | no | real data: clonal structure and selection present (not gated) |

## 3. Survey (effective tolerance share >= 0.05 required to test)

| Design | M | L | k=2 found | k=2 used | k=2 eff | k=2 | k=3 found | k=3 used | k=3 eff | k=3 | Note |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| `sarscov2_rbd_nt_perm_global` | 5123 | 669 | 3.83 | 91.0 | 0.920 | TEST | 0.30 | 25.2 | 0.768 | TEST |  |
| `sarscov2_rbd_nt_perm_clade` | 5123 | 669 | 3.48 | 78.8 | 0.894 | TEST | 0.04 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.04, used=0.00 < 1.0) |
| `sarscov2_rbd_nt_phylo` | 3049 | 669 | 3.25 | 90.8 | 0.793 | TEST | 0.04 | 1.5 | 0.375 | TEST |  |
| `sarscov2_rbd_nt_real` | 5123 | 669 | 3.76 | 92.0 | 0.907 | TEST | 0.19 | 8.8 | 0.901 | TEST |  |
| `sarscov2_rbd_aa_perm_global` | 5123 | 223 | 5.50 | 98.0 | 0.982 | TEST | 0.83 | 50.8 | 0.904 | TEST |  |
| `sarscov2_rbd_aa_perm_clade` | 5123 | 223 | 5.02 | 89.5 | 0.950 | TEST | 0.12 | 2.0 | 1.000 | TEST |  |
| `sarscov2_rbd_aa_phylo` | 3049 | 223 | 5.00 | 95.8 | 0.842 | TEST | 0.29 | 11.5 | 0.738 | TEST |  |
| `sarscov2_rbd_aa_real` | 5123 | 223 | 5.43 | 97.8 | 0.980 | TEST | 0.64 | 30.2 | 0.921 | TEST |  |
| `sarscov2_orf8_nt_perm_global` | 5123 | 366 | 0.00 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | narrow MAF span (0.013..0.045, range 0.031 <= 0.10) |
| `sarscov2_orf8_nt_real` | 5123 | 366 | 0.00 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | narrow MAF span (0.013..0.045, range 0.031 <= 0.10) |
| `starr_rbd_lib1` | 98569 | 201 | 7.96 | 100.0 | 0.000 | cannot test | 7.93 | 96.0 | 0.000 | cannot test | narrow MAF span (0.005..0.042, range 0.037 <= 0.10) |
| `starr_rbd_lib2` | 96512 | 201 | 7.98 | 100.0 | 0.000 | cannot test | 7.94 | 97.5 | 0.000 | cannot test | narrow MAF span (0.005..0.040, range 0.035 <= 0.10) |
| `starr_rbd_lib1_perm` | 98569 | 201 | 8.00 | 100.0 | 0.000 | cannot test | 7.94 | 99.8 | 0.000 | cannot test | narrow MAF span (0.005..0.042, range 0.037 <= 0.10) |
| `starr_rbd_bin4_real` | 88629 | 201 | 7.97 | 100.0 | 0.000 | cannot test | 7.94 | 97.8 | 0.000 | cannot test | narrow MAF span (0.005..0.041, range 0.036 <= 0.10) |
| `pf7_csp_aa_perm_global` | 11260 | 121 | 2.50 | 85.2 | 0.928 | TEST | 0.44 | 38.8 | 0.976 | TEST |  |
| `pf7_csp_aa_perm_pop` | 11260 | 121 | 2.48 | 87.2 | 0.940 | TEST | 0.39 | 33.5 | 0.926 | TEST |  |
| `pf7_csp_aa_real` | 11260 | 121 | 2.35 | 86.5 | 0.922 | TEST | 0.21 | 10.5 | 0.956 | TEST |  |
| `pf7_csp_nt_perm_global` | 11260 | 366 | 2.09 | 80.0 | 0.903 | TEST | 0.25 | 21.5 | 0.963 | TEST |  |
| `pf7_csp_nt_perm_pop` | 11260 | 366 | 1.98 | 73.8 | 0.888 | TEST | 0.17 | 13.2 | 0.964 | TEST |  |
| `pf7_csp_nt_real` | 11260 | 366 | 2.17 | 77.5 | 0.913 | TEST | 0.06 | 1.8 | 1.000 | TEST |  |
| `pf7_pfcrt_aa_perm_global` | 12389 | 424 | 0.27 | 22.2 | 0.736 | TEST | 0.01 | 0.8 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.75 < 1.0) |
| `pf7_pfcrt_aa_perm_pop` | 12389 | 424 | 0.28 | 22.2 | 0.621 | TEST | 0.01 | 0.5 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.50 < 1.0) |
| `pf7_pfcrt_aa_real` | 12389 | 424 | 0.26 | 20.2 | 0.666 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `pf7_pfcrt_nt_perm_global` | 12389 | 1275 | 0.20 | 15.5 | 0.637 | TEST | 0.01 | 1.5 | 0.750 | TEST |  |
| `pf7_pfcrt_nt_real` | 12389 | 1275 | 0.19 | 13.5 | 0.606 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_rpoB_perm_global` | 15228 | 1172 | 0.72 | 49.2 | 0.328 | TEST | 0.01 | 0.2 | 0.250 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.25 < 1.0) |
| `mtb_rpoB_perm_lineage` | 15228 | 1172 | 0.68 | 43.5 | 0.270 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_rpoB_perm_site` | 15228 | 1172 | 0.69 | 46.0 | 0.279 | TEST | 0.01 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.00 < 1.0) |
| `mtb_rpoB_real` | 15228 | 1172 | 0.74 | 51.5 | 0.331 | TEST | 0.01 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.00 < 1.0) |
| `mtb_katG_perm_global` | 15228 | 740 | 0.07 | 6.5 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | effective tolerance share 0.000 < 0.05 |
| `mtb_katG_perm_lineage` | 15228 | 740 | 0.03 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | too few used targets at k=2 (mean found=0.03, used=0.00 < 1.0) |
| `mtb_katG_real` | 15228 | 740 | 0.10 | 10.2 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | effective tolerance share 0.000 < 0.05 |

## 4. Null calibration (decisive runs; gate: |z_mean| <= 0.15 AND rej inside exact binom 95%)

| Design | k | Src | Testable@k | Arm | n | Found (0 / 1-3 / 4-7 / 8) | Eff | z_mean | z_sd | Rej [lo,hi] | Status | Shift (loose-base) |
|---|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|
| `sarscov2_rbd_nt_perm_global` | 2 | confirm | yes | `defaults` | 16 | 1.10 (0.42/0.52/0.06/0.00) | 0.000 | -0.000 | 0.499 | 0/16 [0,3] | **within** |  |
| `sarscov2_rbd_nt_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 3.96 (0.07/0.40/0.42/0.12) | 0.933 | +0.030 | 0.956 | 0/16 [0,3] | **within** | +0.031 ± 0.214 |
| `sarscov2_rbd_nt_perm_global` | 3 | initial | yes | `shift_only` | 10 | 0.06 (0.94/0.06/0.00/0.00) | 0.000 | +0.025 | 1.008 | 0/10 [0,2] | **within** |  |
| `sarscov2_rbd_nt_perm_global` | 3 | initial | yes | `defaults` | 10 | 0.32 (0.74/0.26/0.00/0.00) | 0.848 | +0.140 | 0.867 | 0/10 [0,2] | **within** | +0.115 ± 0.353 |
| `sarscov2_rbd_nt_perm_clade` | 2 | confirm | yes | `defaults` | 16 | 0.98 (0.44/0.52/0.04/0.00) | 0.000 | +0.314 | 1.037 | 2/16 [0,3] | **high** |  |
| `sarscov2_rbd_nt_perm_clade` | 2 | confirm | yes | `k2_tail` | 16 | 3.57 (0.08/0.47/0.37/0.08) | 0.921 | +0.023 | 1.039 | 1/16 [0,3] | **within** | -0.291 ± 0.172 |
| `sarscov2_rbd_nt_perm_clade` | 3 | initial | no | `shift_only` | 1 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `sarscov2_rbd_nt_perm_clade` | 3 | initial | no | `defaults` | 3 | 0.04 (0.96/0.04/0.00/0.00) | 0.300 | +0.408 | 1.225 | 0/3 [0,1] | **high** | n/a |
| `sarscov2_rbd_nt_phylo` | 2 | confirm | yes | `defaults` | 16 | 1.57 (0.34/0.52/0.13/0.00) | 0.000 | +0.423 | 0.790 | 0/16 [0,3] | **high** |  |
| `sarscov2_rbd_nt_phylo` | 2 | confirm | yes | `k2_tail` | 16 | 3.42 (0.08/0.46/0.39/0.06) | 0.826 | +0.590 | 0.808 | 1/16 [0,3] | **high** | +0.167 ± 0.156 |
| `sarscov2_rbd_nt_phylo` | 3 | confirm | yes | `shift_only` | 4 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.000 | 1.155 | 0/4 [0,1] | **within** |  |
| `sarscov2_rbd_nt_phylo` | 3 | confirm | yes | `defaults` | 13 | 0.07 (0.94/0.06/0.00/0.00) | 0.745 | -0.208 | 1.119 | 0/13 [0,2] | **low** | -0.208 ± 0.655 |
| `sarscov2_rbd_nt_real` | 2 | initial | yes | `defaults` | 10 | 1.14 (0.42/0.51/0.07/0.00) | 0.000 | +0.043 | 0.865 | 0/10 [0,2] | **within** |  |
| `sarscov2_rbd_nt_real` | 2 | initial | yes | `k2_tail` | 10 | 3.87 (0.08/0.40/0.39/0.13) | 0.923 | -0.070 | 1.068 | 1/10 [0,2] | **within** | -0.113 ± 0.174 |
| `sarscov2_rbd_nt_real` | 3 | initial | yes | `shift_only` | 6 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.027 | 1.032 | 0/6 [0,2] | **within** |  |
| `sarscov2_rbd_nt_real` | 3 | initial | yes | `defaults` | 10 | 0.18 (0.84/0.16/0.00/0.00) | 0.909 | -0.046 | 1.034 | 1/10 [0,2] | **within** | -0.073 ± 0.533 |
| `sarscov2_rbd_aa_perm_global` | 2 | initial | yes | `defaults` | 10 | 1.57 (0.30/0.57/0.13/0.00) | 0.000 | -0.039 | 0.901 | 0/10 [0,2] | **within** |  |
| `sarscov2_rbd_aa_perm_global` | 2 | initial | yes | `k2_tail` | 10 | 5.42 (0.02/0.23/0.44/0.31) | 0.979 | +0.047 | 0.866 | 1/10 [0,2] | **within** | +0.087 ± 0.293 |
| `sarscov2_rbd_aa_perm_global` | 3 | confirm | yes | `shift_only` | 16 | 0.11 (0.89/0.11/0.00/0.00) | 0.000 | +0.063 | 1.302 | 2/16 [0,3] | **within** |  |
| `sarscov2_rbd_aa_perm_global` | 3 | confirm | yes | `defaults` | 16 | 0.88 (0.46/0.51/0.03/0.00) | 0.921 | +0.151 | 1.057 | 1/16 [0,3] | **high** | +0.089 ± 0.234 |
| `sarscov2_rbd_aa_perm_clade` | 2 | initial | yes | `defaults` | 10 | 1.45 (0.33/0.57/0.10/0.00) | 0.000 | -0.042 | 0.730 | 0/10 [0,2] | **within** |  |
| `sarscov2_rbd_aa_perm_clade` | 2 | initial | yes | `k2_tail` | 10 | 4.92 (0.03/0.30/0.44/0.23) | 0.950 | -0.107 | 0.771 | 0/10 [0,2] | **within** | -0.065 ± 0.211 |
| `sarscov2_rbd_aa_perm_clade` | 3 | confirm | yes | `shift_only` | 2 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | -1.000 | 0.000 | 0/2 [0,1] | **low** |  |
| `sarscov2_rbd_aa_perm_clade` | 3 | confirm | yes | `defaults` | 12 | 0.15 (0.87/0.13/0.00/0.00) | 0.672 | -0.610 | 0.879 | 0/12 [0,2] | **low** | +0.390 ± 0.254 |
| `sarscov2_rbd_aa_phylo` | 2 | confirm | yes | `defaults` | 16 | 2.38 (0.28/0.44/0.23/0.04) | 0.000 | +0.118 | 1.066 | 0/16 [0,3] | **within** |  |
| `sarscov2_rbd_aa_phylo` | 2 | confirm | yes | `k2_tail` | 16 | 4.79 (0.04/0.29/0.45/0.22) | 0.820 | +0.247 | 1.059 | 2/16 [0,3] | **high** | +0.130 ± 0.133 |
| `sarscov2_rbd_aa_phylo` | 3 | confirm | yes | `shift_only` | 12 | 0.07 (0.93/0.07/0.00/0.00) | 0.000 | +0.048 | 0.672 | 0/12 [0,2] | **within** |  |
| `sarscov2_rbd_aa_phylo` | 3 | confirm | yes | `defaults` | 16 | 0.30 (0.75/0.25/0.00/0.00) | 0.782 | +0.395 | 0.768 | 2/16 [0,3] | **high** | +0.347 ± 0.273 |
| `sarscov2_rbd_aa_real` | 2 | initial | yes | `defaults` | 10 | 1.58 (0.31/0.57/0.12/0.00) | 0.000 | -0.080 | 1.284 | 1/10 [0,2] | **within** |  |
| `sarscov2_rbd_aa_real` | 2 | initial | yes | `k2_tail` | 10 | 5.41 (0.02/0.21/0.47/0.29) | 0.984 | +0.194 | 0.868 | 0/10 [0,2] | **high** | +0.273 ± 0.236 |
| `sarscov2_rbd_aa_real` | 3 | initial | yes | `shift_only` | 10 | 0.06 (0.94/0.06/0.00/0.00) | 0.000 | -0.168 | 1.295 | 1/10 [0,2] | **low** |  |
| `sarscov2_rbd_aa_real` | 3 | initial | yes | `defaults` | 10 | 0.59 (0.57/0.43/0.01/0.00) | 0.938 | +0.717 | 0.968 | 2/10 [0,2] | **high** | +0.885 ± 0.402 |
| `pf7_csp_aa_perm_global` | 2 | confirm | yes | `defaults` | 16 | 0.46 (0.66/0.34/0.00/0.00) | 0.000 | -0.107 | 0.910 | 0/16 [0,3] | **within** |  |
| `pf7_csp_aa_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 2.51 (0.14/0.62/0.24/0.00) | 0.933 | -0.078 | 0.894 | 1/16 [0,3] | **within** | +0.029 ± 0.219 |
| `pf7_csp_aa_perm_global` | 3 | confirm | yes | `shift_only` | 15 | 0.03 (0.97/0.03/0.00/0.00) | 0.000 | -0.138 | 1.144 | 0/15 [0,3] | **within** |  |
| `pf7_csp_aa_perm_global` | 3 | confirm | yes | `defaults` | 16 | 0.43 (0.65/0.35/0.00/0.00) | 0.963 | -0.369 | 1.188 | 1/16 [0,3] | **low** | -0.230 ± 0.349 |
| `pf7_csp_aa_perm_pop` | 2 | confirm | yes | `defaults` | 16 | 0.43 (0.68/0.33/0.00/0.00) | 0.000 | -0.046 | 1.045 | 1/16 [0,3] | **within** |  |
| `pf7_csp_aa_perm_pop` | 2 | confirm | yes | `k2_tail` | 16 | 2.46 (0.16/0.59/0.24/0.00) | 0.937 | -0.186 | 1.254 | 1/16 [0,3] | **low** | -0.140 ± 0.282 |
| `pf7_csp_aa_perm_pop` | 3 | confirm | yes | `shift_only` | 14 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | -0.216 | 1.181 | 1/14 [0,3] | **low** |  |
| `pf7_csp_aa_perm_pop` | 3 | confirm | yes | `defaults` | 16 | 0.38 (0.69/0.31/0.00/0.00) | 0.959 | -0.425 | 1.036 | 0/16 [0,3] | **low** | -0.209 ± 0.408 |
| `pf7_csp_aa_real` | 2 | initial | yes | `defaults` | 10 | 0.42 (0.68/0.32/0.00/0.00) | 0.000 | +0.219 | 1.039 | 1/10 [0,2] | **high** |  |
| `pf7_csp_aa_real` | 2 | initial | yes | `k2_tail` | 10 | 2.46 (0.14/0.62/0.24/0.00) | 0.938 | -0.112 | 0.838 | 0/10 [0,2] | **within** | -0.331 ± 0.368 |
| `pf7_csp_aa_real` | 3 | initial | yes | `shift_only` | 5 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.800 | 0.447 | 0/5 [0,1] | **high** |  |
| `pf7_csp_aa_real` | 3 | initial | yes | `defaults` | 10 | 0.23 (0.80/0.20/0.00/0.00) | 0.961 | +0.102 | 0.989 | 0/10 [0,2] | **within** | -0.698 ± 0.371 |
| `pf7_csp_nt_perm_global` | 2 | confirm | yes | `defaults` | 16 | 0.48 (0.64/0.35/0.01/0.00) | 0.000 | +0.116 | 1.153 | 2/16 [0,3] | **within** |  |
| `pf7_csp_nt_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 2.14 (0.21/0.55/0.25/0.00) | 0.904 | +0.198 | 1.129 | 2/16 [0,3] | **high** | +0.082 ± 0.226 |
| `pf7_csp_nt_perm_global` | 3 | confirm | yes | `shift_only` | 14 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.364 | 0.926 | 0/14 [0,3] | **high** |  |
| `pf7_csp_nt_perm_global` | 3 | confirm | yes | `defaults` | 16 | 0.23 (0.81/0.19/0.00/0.00) | 0.951 | +0.342 | 1.119 | 2/16 [0,3] | **high** | -0.022 ± 0.374 |
| `pf7_csp_nt_perm_pop` | 2 | confirm | yes | `defaults` | 16 | 0.49 (0.63/0.36/0.01/0.00) | 0.000 | -0.409 | 1.213 | 0/16 [0,3] | **low** |  |
| `pf7_csp_nt_perm_pop` | 2 | confirm | yes | `k2_tail` | 16 | 2.04 (0.21/0.57/0.22/0.00) | 0.905 | -0.212 | 0.842 | 0/16 [0,3] | **low** | +0.197 ± 0.222 |
| `pf7_csp_nt_perm_pop` | 3 | confirm | yes | `shift_only` | 10 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | -0.010 | 1.155 | 1/10 [0,2] | **within** |  |
| `pf7_csp_nt_perm_pop` | 3 | confirm | yes | `defaults` | 16 | 0.21 (0.81/0.19/0.00/0.00) | 0.941 | +0.103 | 0.637 | 0/16 [0,3] | **within** | +0.113 ± 0.398 |
| `pf7_csp_nt_real` | 2 | initial | yes | `defaults` | 10 | 0.50 (0.63/0.37/0.01/0.00) | 0.000 | -0.312 | 0.993 | 0/10 [0,2] | **low** |  |
| `pf7_csp_nt_real` | 2 | initial | yes | `k2_tail` | 10 | 2.14 (0.22/0.52/0.26/0.00) | 0.916 | -0.273 | 0.865 | 0/10 [0,2] | **low** | +0.039 ± 0.179 |
| `pf7_csp_nt_real` | 3 | initial | yes | `shift_only` | 0 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `pf7_csp_nt_real` | 3 | initial | yes | `defaults` | 7 | 0.05 (0.95/0.05/0.00/0.00) | 0.700 | +0.556 | 1.014 | 1/7 [0,2] | **high** | n/a |
| `pf7_pfcrt_aa_perm_global` | 2 | confirm | yes | `defaults` | 16 | 0.10 (0.90/0.10/0.00/0.00) | 0.000 | -0.119 | 1.460 | 2/16 [0,3] | **within** |  |
| `pf7_pfcrt_aa_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 0.27 (0.78/0.22/0.00/0.00) | 0.682 | +0.079 | 0.884 | 0/16 [0,3] | **within** | +0.198 ± 0.237 |
| `pf7_pfcrt_aa_perm_global` | 3 | initial | no | `shift_only` | 4 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.750 | 0.500 | 0/4 [0,1] | **high** |  |
| `pf7_pfcrt_aa_perm_global` | 3 | initial | no | `defaults` | 7 | 0.01 (0.99/0.01/0.00/0.00) | 0.300 | +0.286 | 1.113 | 0/7 [0,2] | **high** | -0.464 ± 0.489 |
| `pf7_pfcrt_aa_perm_pop` | 2 | confirm | yes | `defaults` | 16 | 0.10 (0.90/0.10/0.00/0.00) | 0.000 | -0.241 | 1.022 | 0/16 [0,3] | **low** |  |
| `pf7_pfcrt_aa_perm_pop` | 2 | confirm | yes | `k2_tail` | 16 | 0.28 (0.78/0.22/0.00/0.00) | 0.719 | -0.073 | 0.864 | 1/16 [0,3] | **within** | +0.168 ± 0.228 |
| `pf7_pfcrt_aa_perm_pop` | 3 | initial | no | `shift_only` | 4 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.750 | 0.500 | 0/4 [0,1] | **high** |  |
| `pf7_pfcrt_aa_perm_pop` | 3 | initial | no | `defaults` | 4 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.750 | 0.500 | 0/4 [0,1] | **high** | +0.000 ± 0.000 |
| `pf7_pfcrt_aa_real` | 2 | initial | yes | `defaults` | 10 | 0.11 (0.89/0.11/0.00/0.00) | 0.000 | -0.207 | 1.025 | 0/10 [0,2] | **low** |  |
| `pf7_pfcrt_aa_real` | 2 | initial | yes | `k2_tail` | 10 | 0.27 (0.79/0.21/0.00/0.00) | 0.643 | -0.127 | 1.230 | 1/10 [0,2] | **within** | +0.079 ± 0.252 |
| `pf7_pfcrt_aa_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `pf7_pfcrt_aa_real` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `pf7_pfcrt_nt_perm_global` | 2 | confirm | yes | `defaults` | 16 | 0.06 (0.95/0.05/0.00/0.00) | 0.000 | +0.080 | 1.217 | 2/16 [0,3] | **within** |  |
| `pf7_pfcrt_nt_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 0.21 (0.84/0.15/0.00/0.00) | 0.701 | -0.057 | 1.147 | 1/16 [0,3] | **within** | -0.136 ± 0.227 |
| `pf7_pfcrt_nt_perm_global` | 3 | confirm | yes | `shift_only` | 2 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | -1.000 | 0.000 | 0/2 [0,1] | **low** |  |
| `pf7_pfcrt_nt_perm_global` | 3 | confirm | yes | `defaults` | 14 | 0.01 (0.99/0.01/0.00/0.00) | 0.781 | -0.037 | 1.085 | 1/14 [0,3] | **within** | +0.963 ± 0.290 |
| `pf7_pfcrt_nt_real` | 2 | initial | yes | `defaults` | 10 | 0.07 (0.94/0.06/0.00/0.00) | 0.000 | +0.403 | 0.990 | 0/10 [0,2] | **high** |  |
| `pf7_pfcrt_nt_real` | 2 | initial | yes | `k2_tail` | 10 | 0.22 (0.84/0.15/0.01/0.00) | 0.622 | +0.571 | 0.886 | 1/10 [0,2] | **high** | +0.169 ± 0.297 |
| `pf7_pfcrt_nt_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `pf7_pfcrt_nt_real` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `mtb_rpoB_perm_global` | 2 | confirm | yes | `defaults` | 16 | 0.53 (0.61/0.39/0.00/0.00) | 0.000 | +0.180 | 1.331 | 1/16 [0,3] | **high** |  |
| `mtb_rpoB_perm_global` | 2 | confirm | yes | `k2_tail` | 16 | 0.76 (0.49/0.51/0.00/0.00) | 0.304 | +0.199 | 1.487 | 2/16 [0,3] | **high** | +0.019 ± 0.129 |
| `mtb_rpoB_perm_global` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_perm_global` | 3 | initial | no | `defaults` | 1 | 0.00 (1.00/0.00/0.00/0.00) | 0.100 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `mtb_rpoB_perm_lineage` | 2 | confirm | yes | `defaults` | 16 | 0.48 (0.64/0.36/0.00/0.00) | 0.000 | +0.238 | 1.171 | 3/16 [0,3] | **high** |  |
| `mtb_rpoB_perm_lineage` | 2 | confirm | yes | `k2_tail` | 16 | 0.67 (0.52/0.48/0.00/0.00) | 0.279 | +0.082 | 1.070 | 1/16 [0,3] | **within** | -0.155 ± 0.110 |
| `mtb_rpoB_perm_lineage` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_perm_lineage` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `mtb_rpoB_perm_site` | 2 | confirm | yes | `defaults` | 16 | 0.46 (0.65/0.35/0.00/0.00) | 0.000 | +0.118 | 0.901 | 1/16 [0,3] | **within** |  |
| `mtb_rpoB_perm_site` | 2 | confirm | yes | `k2_tail` | 16 | 0.68 (0.52/0.48/0.00/0.00) | 0.297 | +0.249 | 0.840 | 0/16 [0,3] | **high** | +0.131 ± 0.199 |
| `mtb_rpoB_perm_site` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_perm_site` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `mtb_rpoB_real` | 2 | initial | yes | `defaults` | 10 | 0.50 (0.63/0.37/0.00/0.00) | 0.000 | -0.339 | 1.456 | 2/10 [0,2] | **low** |  |
| `mtb_rpoB_real` | 2 | initial | yes | `k2_tail` | 10 | 0.73 (0.49/0.50/0.00/0.00) | 0.308 | -0.102 | 1.508 | 2/10 [0,2] | **within** | +0.237 ± 0.156 |
| `mtb_rpoB_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_real` | 3 | initial | no | `defaults` | 0 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |

### Initial `10`-set results that triggered `16`-set confirmation (23 gated testable pairs)

| Design | k | Base arm | z_mean | Rej [lo,hi] | Status | Loose arm | z_mean | Rej [lo,hi] | Status | Shift (loose-base) |
|---|---:|---|---:|---|---|---|---:|---|---|---:|
| `sarscov2_rbd_nt_perm_global` | 2 | `defaults` | -0.225 | 0/10 [0,2] | low | `k2_tail` | +0.044 | 1/10 [0,2] | within | +0.269 ± 0.351 |
| `sarscov2_rbd_nt_perm_clade` | 2 | `defaults` | +0.429 | 1/10 [0,2] | high | `k2_tail` | +0.033 | 0/10 [0,2] | within | -0.395 ± 0.180 |
| `sarscov2_rbd_nt_phylo` | 2 | `defaults` | -0.159 | 0/10 [0,2] | low | `k2_tail` | -0.353 | 0/10 [0,2] | low | -0.194 ± 0.195 |
| `sarscov2_rbd_nt_phylo` | 3 | `shift_only` | -0.667 | 0/3 [0,1] | low | `defaults` | -0.125 | 0/8 [0,2] | within | +0.542 ± 0.445 |
| `sarscov2_rbd_aa_perm_global` | 3 | `shift_only` | -0.400 | 0/10 [0,2] | low | `defaults` | -0.468 | 0/10 [0,2] | low | -0.068 ± 0.233 |
| `sarscov2_rbd_aa_perm_clade` | 3 | `shift_only` | -1.000 | 0/2 [0,1] | low | `defaults` | -0.341 | 0/10 [0,2] | low | +0.659 ± 0.232 |
| `sarscov2_rbd_aa_phylo` | 2 | `defaults` | -0.345 | 0/10 [0,2] | low | `k2_tail` | +0.160 | 0/10 [0,2] | high | +0.505 ± 0.158 |
| `sarscov2_rbd_aa_phylo` | 3 | `shift_only` | +0.257 | 1/10 [0,2] | high | `defaults` | +0.073 | 0/10 [0,2] | within | -0.184 ± 0.402 |
| `pf7_csp_aa_perm_global` | 2 | `defaults` | +0.193 | 0/10 [0,2] | high | `k2_tail` | +0.418 | 1/10 [0,2] | high | +0.225 ± 0.249 |
| `pf7_csp_aa_perm_global` | 3 | `shift_only` | +0.140 | 0/10 [0,2] | within | `defaults` | -0.278 | 0/10 [0,2] | low | -0.418 ± 0.307 |
| `pf7_csp_aa_perm_pop` | 2 | `defaults` | -0.074 | 0/10 [0,2] | within | `k2_tail` | -0.485 | 0/10 [0,2] | low | -0.411 ± 0.254 |
| `pf7_csp_aa_perm_pop` | 3 | `shift_only` | -0.264 | 0/10 [0,2] | low | `defaults` | -0.554 | 0/10 [0,2] | low | -0.291 ± 0.519 |
| `pf7_csp_nt_perm_global` | 2 | `defaults` | +0.252 | 0/10 [0,2] | high | `k2_tail` | +0.111 | 0/10 [0,2] | within | -0.141 ± 0.209 |
| `pf7_csp_nt_perm_global` | 3 | `shift_only` | +0.023 | 0/7 [0,2] | within | `defaults` | -0.503 | 0/10 [0,2] | low | -0.526 ± 0.482 |
| `pf7_csp_nt_perm_pop` | 2 | `defaults` | -0.404 | 0/10 [0,2] | low | `k2_tail` | -0.458 | 0/10 [0,2] | low | -0.054 ± 0.240 |
| `pf7_csp_nt_perm_pop` | 3 | `shift_only` | -0.515 | 0/5 [0,1] | low | `defaults` | -0.034 | 0/10 [0,2] | within | +0.482 ± 0.443 |
| `pf7_pfcrt_aa_perm_global` | 2 | `defaults` | -0.768 | 0/10 [0,2] | low | `k2_tail` | -0.868 | 0/10 [0,2] | low | -0.099 ± 0.249 |
| `pf7_pfcrt_aa_perm_pop` | 2 | `defaults` | -0.019 | 0/10 [0,2] | within | `k2_tail` | +0.182 | 0/10 [0,2] | high | +0.200 ± 0.299 |
| `pf7_pfcrt_nt_perm_global` | 2 | `defaults` | +0.479 | 1/10 [0,2] | high | `k2_tail` | +0.332 | 1/10 [0,2] | high | -0.147 ± 0.315 |
| `pf7_pfcrt_nt_perm_global` | 3 | `shift_only` | n/a | n/a | insufficient_z | `defaults` | +0.019 | 1/8 [0,2] | within | n/a |
| `mtb_rpoB_perm_global` | 2 | `defaults` | +0.426 | 1/10 [0,2] | high | `k2_tail` | +0.599 | 1/10 [0,2] | high | +0.172 ± 0.157 |
| `mtb_rpoB_perm_lineage` | 2 | `defaults` | -0.393 | 0/10 [0,2] | low | `k2_tail` | -0.404 | 0/10 [0,2] | low | -0.011 ± 0.073 |
| `mtb_rpoB_perm_site` | 2 | `defaults` | -0.066 | 1/10 [0,2] | within | `k2_tail` | -0.371 | 0/10 [0,2] | low | -0.305 ± 0.145 |

## 5. Direction diagnostic (twins at tolerance level: twin MAF minus target MAF)

| Design | Data type | k | Eff | Tol twin-cols | Target MAF | Twin MAF | Signed MAF diff | z_shift (loose-base) | SE | Sign match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sarscov2_rbd_nt_perm_global` | viral_nt | 2 | 0.933 | 12298 | 0.168 | 0.161 | -0.0065 | +0.031 | 0.214 | no |
| `sarscov2_rbd_nt_perm_global` | viral_nt | 3 | 0.848 | 843 | 0.172 | 0.173 | +0.0016 | +0.115 | 0.353 | yes |
| `sarscov2_rbd_nt_perm_clade` | viral_nt | 2 | 0.921 | 9794 | 0.175 | 0.173 | -0.0020 | -0.291 | 0.172 | yes |
| `sarscov2_rbd_nt_phylo` | viral_nt_phylo | 2 | 0.826 | 9650 | 0.096 | 0.092 | -0.0038 | +0.167 | 0.156 | no |
| `sarscov2_rbd_nt_phylo` | viral_nt_phylo | 3 | 0.745 | 87 | 0.143 | 0.180 | +0.0371 | -0.208 | 0.655 | no |
| `sarscov2_rbd_aa_perm_global` | viral_aa | 2 | 0.979 | 10744 | 0.185 | 0.180 | -0.0046 | +0.087 | 0.293 | no |
| `sarscov2_rbd_aa_perm_global` | viral_aa | 3 | 0.921 | 3993 | 0.191 | 0.189 | -0.0024 | +0.089 | 0.234 | no |
| `sarscov2_rbd_aa_perm_clade` | viral_aa | 2 | 0.950 | 8954 | 0.192 | 0.191 | -0.0010 | -0.065 | 0.211 | yes |
| `sarscov2_rbd_aa_perm_clade` | viral_aa | 3 | 0.672 | 105 | 0.213 | 0.234 | +0.0219 | +0.390 | 0.254 | yes |
| `sarscov2_rbd_aa_phylo` | viral_aa_phylo | 2 | 0.820 | 12874 | 0.106 | 0.101 | -0.0052 | +0.130 | 0.133 | no |
| `sarscov2_rbd_aa_phylo` | viral_aa_phylo | 3 | 0.782 | 624 | 0.153 | 0.147 | -0.0061 | +0.347 | 0.273 | no |
| `pf7_csp_aa_perm_global` | pathogen_aa | 2 | 0.933 | 7770 | 0.171 | 0.177 | +0.0058 | +0.029 | 0.219 | yes |
| `pf7_csp_aa_perm_global` | pathogen_aa | 3 | 0.963 | 2013 | 0.177 | 0.177 | +0.0000 | -0.230 | 0.349 | no |
| `pf7_csp_aa_perm_pop` | pathogen_aa | 2 | 0.937 | 7630 | 0.178 | 0.176 | -0.0026 | -0.140 | 0.282 | yes |
| `pf7_csp_aa_perm_pop` | pathogen_aa | 3 | 0.959 | 1749 | 0.173 | 0.180 | +0.0063 | -0.209 | 0.408 | no |
| `pf7_csp_nt_perm_global` | pathogen_nt | 2 | 0.904 | 6584 | 0.126 | 0.124 | -0.0018 | +0.082 | 0.226 | no |
| `pf7_csp_nt_perm_global` | pathogen_nt | 3 | 0.951 | 1053 | 0.135 | 0.119 | -0.0153 | -0.022 | 0.374 | yes |
| `pf7_csp_nt_perm_pop` | pathogen_nt | 2 | 0.905 | 6236 | 0.125 | 0.126 | +0.0012 | +0.197 | 0.222 | yes |
| `pf7_csp_nt_perm_pop` | pathogen_nt | 3 | 0.941 | 858 | 0.135 | 0.144 | +0.0098 | +0.113 | 0.398 | yes |
| `pf7_pfcrt_aa_perm_global` | pathogen_aa | 2 | 0.682 | 632 | 0.164 | 0.149 | -0.0151 | +0.198 | 0.237 | no |
| `pf7_pfcrt_aa_perm_pop` | pathogen_aa | 2 | 0.719 | 676 | 0.146 | 0.155 | +0.0092 | +0.168 | 0.228 | yes |
| `pf7_pfcrt_nt_perm_global` | pathogen_nt | 2 | 0.701 | 482 | 0.155 | 0.161 | +0.0060 | -0.136 | 0.227 | no |
| `pf7_pfcrt_nt_perm_global` | pathogen_nt | 3 | 0.781 | 60 | 0.155 | 0.179 | +0.0239 | +0.963 | 0.290 | yes |
| `mtb_rpoB_perm_global` | bacteria_bin | 2 | 0.304 | 852 | 0.045 | 0.048 | +0.0028 | +0.019 | 0.129 | yes |
| `mtb_rpoB_perm_lineage` | bacteria_bin | 2 | 0.279 | 614 | 0.051 | 0.053 | +0.0018 | -0.155 | 0.110 | no |
| `mtb_rpoB_perm_site` | bacteria_bin | 2 | 0.297 | 722 | 0.052 | 0.053 | +0.0006 | +0.131 | 0.199 | yes |

- Sign concordance overall: `13/26`, Pearson r=`0.202` (p=`0.321`), Spearman rho=`-0.035` (p=`0.867`)
- k=2: `8/16`; k=3: `5/10`; |z_shift| > 2*SE only: `1/1`

## 6. Conclusions

**a. k = 3 under defaults — any null design anti-conservative (`high`)?** YES (3 high, 4 low, 3 within out of 10 tested gated null designs). High: `sarscov2_rbd_aa_perm_global`, `sarscov2_rbd_aa_phylo`, `pf7_csp_nt_perm_global`. Low: `sarscov2_rbd_nt_phylo`, `sarscov2_rbd_aa_perm_clade`, `pf7_csp_aa_perm_global`, `pf7_csp_aa_perm_pop`.

**b. k = 2 opt-in tail — reproduces HIVdb upward bias?** Across 16 tested gated null designs: high=5, low=2, within=9. High: `sarscov2_rbd_nt_phylo`, `sarscov2_rbd_aa_phylo`, `pf7_csp_nt_perm_global`, `mtb_rpoB_perm_global`, `mtb_rpoB_perm_site`. Low: `pf7_csp_aa_perm_pop`, `pf7_csp_nt_perm_pop`.

| Data type | high | low | within | +shift | -shift |
|---|---:|---:|---:|---:|---:|
| `bacteria_bin` | 2 | 0 | 1 | 2 | 1 |
| `pathogen_aa` | 0 | 1 | 3 | 3 | 1 |
| `pathogen_nt` | 1 | 1 | 1 | 2 | 1 |
| `viral_aa` | 0 | 0 | 2 | 1 | 1 |
| `viral_aa_phylo` | 1 | 0 | 0 | 1 | 0 |
| `viral_nt` | 0 | 0 | 2 | 1 | 1 |
| `viral_nt_phylo` | 1 | 0 | 0 | 1 | 0 |

**c. Does direction track data type, k, or signed MAF difference?** Signed MAF diff concordance: `13/26` overall (`1/1` for |z_shift| > 2*SE).

| Grouping | n | +shift | -shift | mean z_shift |
|---|---:|---:|---:|---:|
| `k=2` | 16 | 11 | 5 | +0.028 |
| `k=3` | 10 | 6 | 4 | +0.135 |
| `bacteria_bin` | 3 | 2 | 1 | -0.002 |
| `pathogen_aa` | 6 | 3 | 3 | -0.030 |
| `pathogen_nt` | 6 | 4 | 2 | +0.199 |
| `viral_aa` | 4 | 3 | 1 | +0.125 |
| `viral_aa_phylo` | 2 | 2 | 0 | +0.238 |
| `viral_nt` | 3 | 2 | 1 | -0.049 |
| `viral_nt_phylo` | 2 | 1 | 1 | -0.021 |

**d. Designs that could not test the question and why:**
- `sarscov2_orf8_nt_perm_global` (both k=2 and k=3): narrow MAF span (0.013..0.045, range 0.031 <= 0.10); k=3: narrow MAF span (0.013..0.045, range 0.031 <= 0.10)
- `sarscov2_orf8_nt_real` (both k=2 and k=3): narrow MAF span (0.013..0.045, range 0.031 <= 0.10); k=3: narrow MAF span (0.013..0.045, range 0.031 <= 0.10)
- `starr_rbd_lib1` (both k=2 and k=3): narrow MAF span (0.005..0.042, range 0.037 <= 0.10); k=3: narrow MAF span (0.005..0.042, range 0.037 <= 0.10)
- `starr_rbd_lib2` (both k=2 and k=3): narrow MAF span (0.005..0.040, range 0.035 <= 0.10); k=3: narrow MAF span (0.005..0.040, range 0.035 <= 0.10)
- `starr_rbd_lib1_perm` (both k=2 and k=3): narrow MAF span (0.005..0.042, range 0.037 <= 0.10); k=3: narrow MAF span (0.005..0.042, range 0.037 <= 0.10)
- `starr_rbd_bin4_real` (both k=2 and k=3): narrow MAF span (0.005..0.041, range 0.036 <= 0.10); k=3: narrow MAF span (0.005..0.041, range 0.036 <= 0.10)
- `mtb_katG_perm_global` (both k=2 and k=3): effective tolerance share 0.000 < 0.05; k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_katG_perm_lineage` (both k=2 and k=3): too few used targets at k=2 (mean found=0.03, used=0.00 < 1.0); k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_katG_real` (both k=2 and k=3): effective tolerance share 0.000 < 0.05; k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `sarscov2_rbd_nt_perm_clade` (k=3 only): too few used targets at k=3 (mean found=0.04, used=0.00 < 1.0)
- `pf7_pfcrt_aa_perm_global` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.75 < 1.0)
- `pf7_pfcrt_aa_perm_pop` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.50 < 1.0)
- `pf7_pfcrt_aa_real` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `pf7_pfcrt_nt_real` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_rpoB_perm_global` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.25 < 1.0)
- `mtb_rpoB_perm_lineage` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_rpoB_perm_site` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.00 < 1.0)
- `mtb_rpoB_real` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.00 < 1.0)
