# External pathogen & DMS validation of twin MAF-tolerance widening (full)

- Commit: `6be8702`
- Seed: `20261219`, `maf_tol = 0.1`, testable threshold `eff >= 0.05`
- Survey sets: `20`, initial calibration sets: `250`, confirmation sets: `1000` (from set index `100000`)
- Total wall time: `507.97 s`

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
| `sarscov2_rbd_nt_perm_global` | 5123 | 669 | 3.86 | 93.0 | 0.931 | TEST | 0.33 | 26.6 | 0.843 | TEST |  |
| `sarscov2_rbd_nt_perm_clade` | 5123 | 669 | 3.57 | 80.0 | 0.906 | TEST | 0.04 | 0.4 | 0.300 | cannot test | k=3: too few used targets at k=3 (mean found=0.04, used=0.40 < 1.0) |
| `sarscov2_rbd_nt_phylo` | 3049 | 669 | 3.34 | 91.2 | 0.808 | TEST | 0.05 | 1.4 | 0.600 | TEST |  |
| `sarscov2_rbd_nt_real` | 5123 | 669 | 3.84 | 92.7 | 0.921 | TEST | 0.18 | 9.5 | 0.889 | TEST |  |
| `sarscov2_rbd_aa_perm_global` | 5123 | 223 | 5.37 | 97.6 | 0.977 | TEST | 0.85 | 53.1 | 0.904 | TEST |  |
| `sarscov2_rbd_aa_perm_clade` | 5123 | 223 | 4.92 | 88.7 | 0.959 | TEST | 0.14 | 2.2 | 0.963 | TEST |  |
| `sarscov2_rbd_aa_phylo` | 3049 | 223 | 4.85 | 95.3 | 0.827 | TEST | 0.31 | 12.1 | 0.778 | TEST |  |
| `sarscov2_rbd_aa_real` | 5123 | 223 | 5.34 | 97.3 | 0.981 | TEST | 0.55 | 26.9 | 0.933 | TEST |  |
| `sarscov2_orf8_nt_perm_global` | 5123 | 366 | 0.00 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | narrow MAF span (0.013..0.045, range 0.031 <= 0.10) |
| `sarscov2_orf8_nt_real` | 5123 | 366 | 0.00 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | narrow MAF span (0.013..0.045, range 0.031 <= 0.10) |
| `starr_rbd_lib1` | 98569 | 201 | 7.98 | 100.0 | 0.000 | cannot test | 7.94 | 97.2 | 0.000 | cannot test | narrow MAF span (0.005..0.042, range 0.037 <= 0.10) |
| `starr_rbd_lib2` | 96512 | 201 | 7.98 | 100.0 | 0.000 | cannot test | 7.96 | 97.8 | 0.000 | cannot test | narrow MAF span (0.005..0.040, range 0.035 <= 0.10) |
| `starr_rbd_lib1_perm` | 98569 | 201 | 7.99 | 100.0 | 0.000 | cannot test | 7.95 | 99.8 | 0.000 | cannot test | narrow MAF span (0.005..0.042, range 0.037 <= 0.10) |
| `starr_rbd_bin4_real` | 88629 | 201 | 7.98 | 100.0 | 0.000 | cannot test | 7.95 | 97.2 | 0.000 | cannot test | narrow MAF span (0.005..0.041, range 0.036 <= 0.10) |
| `pf7_csp_aa_perm_global` | 11260 | 121 | 2.41 | 85.8 | 0.931 | TEST | 0.41 | 34.3 | 0.965 | TEST |  |
| `pf7_csp_aa_perm_pop` | 11260 | 121 | 2.38 | 85.7 | 0.939 | TEST | 0.40 | 33.0 | 0.961 | TEST |  |
| `pf7_csp_aa_real` | 11260 | 121 | 2.45 | 85.6 | 0.929 | TEST | 0.23 | 13.0 | 0.957 | TEST |  |
| `pf7_csp_nt_perm_global` | 11260 | 366 | 2.07 | 79.2 | 0.905 | TEST | 0.21 | 18.0 | 0.944 | TEST |  |
| `pf7_csp_nt_perm_pop` | 11260 | 366 | 2.06 | 77.6 | 0.903 | TEST | 0.18 | 15.2 | 0.944 | TEST |  |
| `pf7_csp_nt_real` | 11260 | 366 | 2.14 | 79.0 | 0.915 | TEST | 0.05 | 1.2 | 0.750 | TEST |  |
| `pf7_pfcrt_aa_perm_global` | 12389 | 424 | 0.29 | 22.4 | 0.690 | TEST | 0.01 | 1.0 | 0.325 | TEST |  |
| `pf7_pfcrt_aa_perm_pop` | 12389 | 424 | 0.28 | 22.2 | 0.695 | TEST | 0.01 | 0.5 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.01, used=0.45 < 1.0) |
| `pf7_pfcrt_aa_real` | 12389 | 424 | 0.27 | 21.4 | 0.691 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `pf7_pfcrt_nt_perm_global` | 12389 | 1275 | 0.20 | 15.4 | 0.649 | TEST | 0.02 | 1.9 | 0.683 | TEST |  |
| `pf7_pfcrt_nt_real` | 12389 | 1275 | 0.21 | 15.7 | 0.653 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_rpoB_perm_global` | 15228 | 1172 | 0.74 | 51.0 | 0.305 | TEST | 0.00 | 0.1 | 0.150 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.15 < 1.0) |
| `mtb_rpoB_perm_lineage` | 15228 | 1172 | 0.69 | 45.2 | 0.275 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_rpoB_perm_site` | 15228 | 1172 | 0.71 | 48.5 | 0.288 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_rpoB_real` | 15228 | 1172 | 0.74 | 50.9 | 0.305 | TEST | 0.00 | 0.0 | 0.000 | cannot test | k=3: too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0) |
| `mtb_katG_perm_global` | 15228 | 740 | 0.06 | 6.3 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | effective tolerance share 0.000 < 0.05 |
| `mtb_katG_perm_lineage` | 15228 | 740 | 0.03 | 0.0 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | too few used targets at k=2 (mean found=0.03, used=0.00 < 1.0) |
| `mtb_katG_real` | 15228 | 740 | 0.08 | 7.8 | 0.000 | cannot test | 0.00 | 0.0 | 0.000 | cannot test | effective tolerance share 0.000 < 0.05 |

## 4. Null calibration (decisive runs; gate: |z_mean| <= 0.15 AND rej inside exact binom 95%)

| Design | k | Src | Testable@k | Arm | n | Found (0 / 1-3 / 4-7 / 8) | Eff | z_mean | z_sd | Rej [lo,hi] | Status | Shift (loose-base) |
|---|---:|---|---|---|---|---|---:|---:|---:|---|---|---:|
| `sarscov2_rbd_nt_perm_global` | 2 | initial | yes | `defaults` | 250 | 1.11 (0.41/0.54/0.05/0.00) | 0.000 | -0.002 | 0.918 | 13/250 [6,20] | **within** |  |
| `sarscov2_rbd_nt_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 3.88 (0.07/0.42/0.39/0.12) | 0.927 | -0.041 | 0.897 | 9/250 [6,20] | **within** | -0.039 ± 0.054 |
| `sarscov2_rbd_nt_perm_global` | 3 | confirm | yes | `shift_only` | 986 | 0.05 (0.96/0.04/0.00/0.00) | 0.000 | +0.021 | 1.027 | 60/986 [36,63] | **within** |  |
| `sarscov2_rbd_nt_perm_global` | 3 | confirm | yes | `defaults` | 1000 | 0.34 (0.73/0.26/0.00/0.00) | 0.879 | +0.013 | 0.978 | 47/1000 [37,64] | **within** | -0.008 ± 0.035 |
| `sarscov2_rbd_nt_perm_clade` | 2 | initial | yes | `defaults` | 250 | 0.97 (0.45/0.52/0.03/0.00) | 0.000 | +0.026 | 0.957 | 10/250 [6,20] | **within** |  |
| `sarscov2_rbd_nt_perm_clade` | 2 | initial | yes | `k2_tail` | 250 | 3.49 (0.09/0.47/0.35/0.08) | 0.913 | -0.048 | 0.986 | 12/250 [6,20] | **within** | -0.073 ± 0.052 |
| `sarscov2_rbd_nt_perm_clade` | 3 | initial | no | `shift_only` | 8 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | -0.250 | 1.035 | 0/8 [0,2] | **low** |  |
| `sarscov2_rbd_nt_perm_clade` | 3 | initial | no | `defaults` | 94 | 0.04 (0.96/0.04/0.00/0.00) | 0.352 | +0.068 | 0.974 | 0/94 [1,9] | **low** | +0.318 ± 0.379 |
| `sarscov2_rbd_nt_phylo` | 2 | initial | yes | `defaults` | 250 | 1.58 (0.33/0.54/0.12/0.00) | 0.000 | +0.061 | 0.975 | 12/250 [6,20] | **within** |  |
| `sarscov2_rbd_nt_phylo` | 2 | initial | yes | `k2_tail` | 250 | 3.36 (0.08/0.48/0.38/0.06) | 0.817 | +0.092 | 0.929 | 15/250 [6,20] | **within** | +0.030 ± 0.048 |
| `sarscov2_rbd_nt_phylo` | 3 | confirm | yes | `shift_only` | 223 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | -0.145 | 1.000 | 0/223 [5,18] | **low** |  |
| `sarscov2_rbd_nt_phylo` | 3 | confirm | yes | `defaults` | 728 | 0.06 (0.95/0.05/0.00/0.00) | 0.616 | -0.040 | 1.017 | 21/728 [25,48] | **low** | +0.105 ± 0.077 |
| `sarscov2_rbd_nt_real` | 2 | initial | yes | `defaults` | 250 | 1.13 (0.41/0.54/0.05/0.00) | 0.000 | -0.034 | 0.935 | 6/250 [6,20] | **within** |  |
| `sarscov2_rbd_nt_real` | 2 | initial | yes | `k2_tail` | 250 | 3.90 (0.06/0.42/0.39/0.12) | 0.926 | -0.127 | 0.974 | 5/250 [6,20] | **low** | -0.094 ± 0.046 |
| `sarscov2_rbd_nt_real` | 3 | initial | yes | `shift_only` | 186 | 0.03 (0.98/0.02/0.00/0.00) | 0.000 | +0.047 | 1.010 | 7/186 [4,16] | **within** |  |
| `sarscov2_rbd_nt_real` | 3 | initial | yes | `defaults` | 250 | 0.19 (0.84/0.16/0.00/0.00) | 0.871 | +0.007 | 0.945 | 9/250 [6,20] | **within** | -0.040 ± 0.095 |
| `sarscov2_rbd_aa_perm_global` | 2 | initial | yes | `defaults` | 250 | 1.56 (0.31/0.56/0.12/0.00) | 0.000 | -0.012 | 0.984 | 9/250 [6,20] | **within** |  |
| `sarscov2_rbd_aa_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 5.31 (0.02/0.24/0.45/0.29) | 0.975 | -0.015 | 0.988 | 11/250 [6,20] | **within** | -0.003 ± 0.052 |
| `sarscov2_rbd_aa_perm_global` | 3 | initial | yes | `shift_only` | 250 | 0.11 (0.90/0.10/0.00/0.00) | 0.000 | -0.009 | 0.959 | 13/250 [6,20] | **within** |  |
| `sarscov2_rbd_aa_perm_global` | 3 | initial | yes | `defaults` | 250 | 0.86 (0.46/0.52/0.02/0.00) | 0.909 | -0.026 | 1.028 | 12/250 [6,20] | **within** | -0.017 ± 0.070 |
| `sarscov2_rbd_aa_perm_clade` | 2 | initial | yes | `defaults` | 250 | 1.43 (0.34/0.56/0.10/0.00) | 0.000 | -0.035 | 0.977 | 12/250 [6,20] | **within** |  |
| `sarscov2_rbd_aa_perm_clade` | 2 | initial | yes | `k2_tail` | 250 | 4.97 (0.03/0.28/0.47/0.22) | 0.963 | -0.091 | 1.053 | 13/250 [6,20] | **within** | -0.056 ± 0.054 |
| `sarscov2_rbd_aa_perm_clade` | 3 | initial | yes | `shift_only` | 45 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | -0.139 | 0.960 | 0/45 [0,5] | **within** |  |
| `sarscov2_rbd_aa_perm_clade` | 3 | initial | yes | `defaults` | 214 | 0.14 (0.88/0.12/0.00/0.00) | 0.792 | -0.016 | 1.054 | 10/214 [5,17] | **within** | +0.123 ± 0.160 |
| `sarscov2_rbd_aa_phylo` | 2 | initial | yes | `defaults` | 250 | 2.52 (0.26/0.43/0.26/0.05) | 0.000 | -0.069 | 1.047 | 12/250 [6,20] | **within** |  |
| `sarscov2_rbd_aa_phylo` | 2 | initial | yes | `k2_tail` | 250 | 4.87 (0.04/0.28/0.44/0.23) | 0.815 | +0.043 | 1.066 | 16/250 [6,20] | **within** | +0.112 ± 0.046 |
| `sarscov2_rbd_aa_phylo` | 3 | initial | yes | `shift_only` | 225 | 0.08 (0.93/0.07/0.00/0.00) | 0.000 | +0.140 | 0.966 | 9/225 [5,18] | **within** |  |
| `sarscov2_rbd_aa_phylo` | 3 | initial | yes | `defaults` | 249 | 0.30 (0.75/0.25/0.00/0.00) | 0.769 | +0.047 | 0.972 | 15/249 [6,20] | **within** | -0.092 ± 0.071 |
| `sarscov2_rbd_aa_real` | 2 | initial | yes | `defaults` | 250 | 1.54 (0.32/0.56/0.12/0.00) | 0.000 | +0.030 | 0.924 | 7/250 [6,20] | **within** |  |
| `sarscov2_rbd_aa_real` | 2 | initial | yes | `k2_tail` | 250 | 5.28 (0.02/0.25/0.45/0.28) | 0.974 | -0.072 | 0.950 | 9/250 [6,20] | **within** | -0.102 ± 0.048 |
| `sarscov2_rbd_aa_real` | 3 | initial | yes | `shift_only` | 239 | 0.06 (0.94/0.06/0.00/0.00) | 0.000 | -0.027 | 0.941 | 11/239 [6,19] | **within** |  |
| `sarscov2_rbd_aa_real` | 3 | initial | yes | `defaults` | 250 | 0.55 (0.60/0.40/0.01/0.00) | 0.919 | +0.068 | 1.029 | 18/250 [6,20] | **within** | +0.095 ± 0.075 |
| `pf7_csp_aa_perm_global` | 2 | initial | yes | `defaults` | 250 | 0.44 (0.67/0.33/0.00/0.00) | 0.000 | -0.023 | 0.964 | 10/250 [6,20] | **within** |  |
| `pf7_csp_aa_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 2.43 (0.15/0.61/0.24/0.00) | 0.931 | +0.037 | 0.970 | 12/250 [6,20] | **within** | +0.060 ± 0.061 |
| `pf7_csp_aa_perm_global` | 3 | initial | yes | `shift_only` | 236 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.050 | 0.987 | 12/236 [6,19] | **within** |  |
| `pf7_csp_aa_perm_global` | 3 | initial | yes | `defaults` | 250 | 0.41 (0.66/0.33/0.00/0.00) | 0.965 | -0.051 | 1.019 | 14/250 [6,20] | **within** | -0.101 ± 0.083 |
| `pf7_csp_aa_perm_pop` | 2 | initial | yes | `defaults` | 250 | 0.43 (0.67/0.33/0.00/0.00) | 0.000 | -0.077 | 0.984 | 8/250 [6,20] | **within** |  |
| `pf7_csp_aa_perm_pop` | 2 | initial | yes | `k2_tail` | 250 | 2.40 (0.15/0.61/0.23/0.00) | 0.929 | -0.003 | 1.069 | 14/250 [6,20] | **within** | +0.074 ± 0.065 |
| `pf7_csp_aa_perm_pop` | 3 | initial | yes | `shift_only` | 226 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.074 | 0.993 | 10/226 [5,18] | **within** |  |
| `pf7_csp_aa_perm_pop` | 3 | initial | yes | `defaults` | 250 | 0.40 (0.67/0.33/0.00/0.00) | 0.963 | -0.051 | 0.976 | 15/250 [6,20] | **within** | -0.125 ± 0.079 |
| `pf7_csp_aa_real` | 2 | initial | yes | `defaults` | 250 | 0.42 (0.68/0.32/0.00/0.00) | 0.000 | +0.065 | 0.921 | 9/250 [6,20] | **within** |  |
| `pf7_csp_aa_real` | 2 | initial | yes | `k2_tail` | 250 | 2.41 (0.15/0.62/0.23/0.00) | 0.930 | -0.011 | 0.994 | 13/250 [6,20] | **within** | -0.075 ± 0.067 |
| `pf7_csp_aa_real` | 3 | initial | yes | `shift_only` | 186 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.063 | 1.033 | 7/186 [4,16] | **within** |  |
| `pf7_csp_aa_real` | 3 | initial | yes | `defaults` | 250 | 0.24 (0.79/0.21/0.00/0.00) | 0.923 | -0.023 | 0.960 | 10/250 [6,20] | **within** | -0.086 ± 0.097 |
| `pf7_csp_nt_perm_global` | 2 | initial | yes | `defaults` | 250 | 0.48 (0.64/0.36/0.00/0.00) | 0.000 | +0.084 | 0.954 | 14/250 [6,20] | **within** |  |
| `pf7_csp_nt_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 2.09 (0.22/0.54/0.24/0.00) | 0.903 | +0.144 | 0.942 | 12/250 [6,20] | **within** | +0.059 ± 0.057 |
| `pf7_csp_nt_perm_global` | 3 | confirm | yes | `shift_only` | 808 | 0.02 (0.98/0.02/0.00/0.00) | 0.000 | +0.013 | 1.012 | 29/808 [29,53] | **within** |  |
| `pf7_csp_nt_perm_global` | 3 | confirm | yes | `defaults` | 1000 | 0.23 (0.80/0.20/0.00/0.00) | 0.936 | -0.006 | 0.965 | 39/1000 [37,64] | **within** | -0.019 ± 0.047 |
| `pf7_csp_nt_perm_pop` | 2 | initial | yes | `defaults` | 250 | 0.47 (0.64/0.36/0.00/0.00) | 0.000 | +0.033 | 0.961 | 11/250 [6,20] | **within** |  |
| `pf7_csp_nt_perm_pop` | 2 | initial | yes | `k2_tail` | 250 | 2.07 (0.22/0.55/0.23/0.00) | 0.906 | -0.102 | 0.989 | 8/250 [6,20] | **within** | -0.135 ± 0.057 |
| `pf7_csp_nt_perm_pop` | 3 | confirm | yes | `shift_only` | 719 | 0.01 (0.99/0.01/0.00/0.00) | 0.000 | +0.039 | 1.011 | 12/719 [25,48] | **low** |  |
| `pf7_csp_nt_perm_pop` | 3 | confirm | yes | `defaults` | 1000 | 0.20 (0.82/0.18/0.00/0.00) | 0.929 | -0.023 | 0.988 | 42/1000 [37,64] | **within** | -0.062 ± 0.049 |
| `pf7_csp_nt_real` | 2 | initial | yes | `defaults` | 250 | 0.50 (0.63/0.37/0.00/0.00) | 0.000 | -0.106 | 0.954 | 8/250 [6,20] | **within** |  |
| `pf7_csp_nt_real` | 2 | initial | yes | `k2_tail` | 250 | 2.10 (0.21/0.54/0.24/0.00) | 0.907 | -0.022 | 1.004 | 13/250 [6,20] | **within** | +0.084 ± 0.060 |
| `pf7_csp_nt_real` | 3 | initial | yes | `shift_only` | 20 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | -0.400 | 0.940 | 0/20 [0,3] | **low** |  |
| `pf7_csp_nt_real` | 3 | initial | yes | `defaults` | 173 | 0.04 (0.96/0.04/0.00/0.00) | 0.639 | -0.074 | 0.992 | 2/173 [4,15] | **low** | +0.326 ± 0.223 |
| `pf7_pfcrt_aa_perm_global` | 2 | initial | yes | `defaults` | 250 | 0.11 (0.89/0.11/0.00/0.00) | 0.000 | -0.048 | 0.973 | 7/250 [6,20] | **within** |  |
| `pf7_pfcrt_aa_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 0.29 (0.78/0.22/0.00/0.00) | 0.696 | -0.056 | 1.003 | 7/250 [6,20] | **within** | -0.008 ± 0.052 |
| `pf7_pfcrt_aa_perm_global` | 3 | confirm | yes | `shift_only` | 266 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | -0.012 | 0.998 | 0/266 [7,21] | **low** |  |
| `pf7_pfcrt_aa_perm_global` | 3 | confirm | yes | `defaults` | 468 | 0.01 (0.99/0.01/0.00/0.00) | 0.234 | -0.032 | 1.000 | 3/468 [15,33] | **low** | -0.020 ± 0.077 |
| `pf7_pfcrt_aa_perm_pop` | 2 | initial | yes | `defaults` | 250 | 0.10 (0.90/0.10/0.00/0.00) | 0.000 | +0.010 | 0.932 | 11/250 [6,20] | **within** |  |
| `pf7_pfcrt_aa_perm_pop` | 2 | initial | yes | `k2_tail` | 250 | 0.29 (0.77/0.23/0.00/0.00) | 0.710 | +0.090 | 0.963 | 10/250 [6,20] | **within** | +0.080 ± 0.051 |
| `pf7_pfcrt_aa_perm_pop` | 3 | initial | no | `shift_only` | 66 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | +0.000 | 1.023 | 0/66 [0,7] | **within** |  |
| `pf7_pfcrt_aa_perm_pop` | 3 | initial | no | `defaults` | 67 | 0.00 (1.00/0.00/0.00/0.00) | 0.004 | -0.015 | 1.022 | 0/67 [0,7] | **within** | -0.015 ± 0.000 |
| `pf7_pfcrt_aa_real` | 2 | initial | yes | `defaults` | 250 | 0.10 (0.90/0.10/0.00/0.00) | 0.000 | +0.002 | 1.036 | 16/250 [6,20] | **within** |  |
| `pf7_pfcrt_aa_real` | 2 | initial | yes | `k2_tail` | 250 | 0.28 (0.78/0.22/0.00/0.00) | 0.696 | +0.033 | 1.044 | 14/250 [6,20] | **within** | +0.030 ± 0.051 |
| `pf7_pfcrt_aa_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `pf7_pfcrt_aa_real` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `pf7_pfcrt_nt_perm_global` | 2 | initial | yes | `defaults` | 249 | 0.06 (0.95/0.05/0.00/0.00) | 0.000 | -0.077 | 1.012 | 11/249 [6,20] | **within** |  |
| `pf7_pfcrt_nt_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 0.21 (0.84/0.15/0.00/0.00) | 0.676 | -0.055 | 1.022 | 12/250 [6,20] | **within** | +0.022 ± 0.062 |
| `pf7_pfcrt_nt_perm_global` | 3 | initial | yes | `shift_only` | 40 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | +0.140 | 0.990 | 0/40 [0,5] | **within** |  |
| `pf7_pfcrt_nt_perm_global` | 3 | initial | yes | `defaults` | 187 | 0.01 (0.99/0.01/0.00/0.00) | 0.647 | -0.018 | 1.020 | 6/187 [4,16] | **within** | -0.157 ± 0.173 |
| `pf7_pfcrt_nt_real` | 2 | initial | yes | `defaults` | 249 | 0.07 (0.95/0.05/0.00/0.00) | 0.000 | +0.077 | 0.997 | 8/249 [6,20] | **within** |  |
| `pf7_pfcrt_nt_real` | 2 | initial | yes | `k2_tail` | 250 | 0.22 (0.84/0.16/0.00/0.00) | 0.679 | +0.061 | 0.962 | 11/250 [6,20] | **within** | -0.016 ± 0.055 |
| `pf7_pfcrt_nt_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `pf7_pfcrt_nt_real` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |
| `mtb_rpoB_perm_global` | 2 | initial | yes | `defaults` | 250 | 0.51 (0.62/0.38/0.00/0.00) | 0.000 | -0.137 | 1.106 | 13/250 [6,20] | **within** |  |
| `mtb_rpoB_perm_global` | 2 | initial | yes | `k2_tail` | 250 | 0.75 (0.49/0.51/0.00/0.00) | 0.307 | -0.034 | 0.992 | 9/250 [6,20] | **within** | +0.103 ± 0.038 |
| `mtb_rpoB_perm_global` | 3 | initial | no | `shift_only` | 2 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | +0.000 | 1.414 | 0/2 [0,1] | **within** |  |
| `mtb_rpoB_perm_global` | 3 | initial | no | `defaults` | 19 | 0.00 (1.00/0.00/0.00/0.00) | 0.068 | +0.180 | 1.038 | 0/19 [0,3] | **high** | +0.180 ± 1.028 |
| `mtb_rpoB_perm_lineage` | 2 | initial | yes | `defaults` | 250 | 0.50 (0.63/0.37/0.00/0.00) | 0.000 | -0.106 | 0.993 | 9/250 [6,20] | **within** |  |
| `mtb_rpoB_perm_lineage` | 2 | initial | yes | `k2_tail` | 250 | 0.71 (0.51/0.49/0.00/0.00) | 0.278 | -0.085 | 0.979 | 12/250 [6,20] | **within** | +0.021 ± 0.034 |
| `mtb_rpoB_perm_lineage` | 3 | initial | no | `shift_only` | 2 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | +0.000 | 1.414 | 0/2 [0,1] | **within** |  |
| `mtb_rpoB_perm_lineage` | 3 | initial | no | `defaults` | 4 | 0.00 (1.00/0.00/0.00/0.00) | 0.008 | +0.500 | 1.000 | 0/4 [0,1] | **high** | +0.500 ± 1.118 |
| `mtb_rpoB_perm_site` | 2 | initial | yes | `defaults` | 250 | 0.49 (0.62/0.38/0.00/0.00) | 0.000 | +0.076 | 1.073 | 14/250 [6,20] | **within** |  |
| `mtb_rpoB_perm_site` | 2 | initial | yes | `k2_tail` | 250 | 0.72 (0.50/0.49/0.00/0.00) | 0.297 | -0.034 | 1.066 | 15/250 [6,20] | **within** | -0.111 ± 0.038 |
| `mtb_rpoB_perm_site` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_perm_site` | 3 | initial | no | `defaults` | 9 | 0.00 (1.00/0.00/0.00/0.00) | 0.036 | +0.556 | 0.882 | 0/9 [0,2] | **high** | n/a |
| `mtb_rpoB_real` | 2 | initial | yes | `defaults` | 250 | 0.51 (0.61/0.39/0.00/0.00) | 0.000 | -0.166 | 1.000 | 11/250 [6,20] | **low** |  |
| `mtb_rpoB_real` | 2 | initial | yes | `k2_tail` | 250 | 0.75 (0.48/0.51/0.00/0.00) | 0.308 | -0.005 | 1.028 | 12/250 [6,20] | **within** | +0.161 ± 0.036 |
| `mtb_rpoB_real` | 3 | initial | no | `shift_only` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** |  |
| `mtb_rpoB_real` | 3 | initial | no | `defaults` | 0 | 0.00 (1.00/0.00/0.00/0.00) | 0.000 | n/a | n/a | n/a | **insufficient_z** | n/a |

### Initial `250`-set results that triggered `1000`-set confirmation (5 gated testable pairs)

| Design | k | Base arm | z_mean | Rej [lo,hi] | Status | Loose arm | z_mean | Rej [lo,hi] | Status | Shift (loose-base) |
|---|---:|---|---:|---|---|---|---:|---|---|---:|
| `sarscov2_rbd_nt_perm_global` | 3 | `shift_only` | -0.142 | 7/249 [6,20] | within | `defaults` | -0.167 | 8/250 [6,20] | low | -0.025 ± 0.071 |
| `sarscov2_rbd_nt_phylo` | 3 | `shift_only` | -0.197 | 0/49 [0,6] | low | `defaults` | -0.002 | 5/175 [4,15] | within | +0.195 ± 0.165 |
| `pf7_csp_nt_perm_global` | 3 | `shift_only` | -0.116 | 3/196 [4,16] | low | `defaults` | -0.063 | 8/250 [6,20] | within | +0.053 ± 0.095 |
| `pf7_csp_nt_perm_pop` | 3 | `shift_only` | +0.030 | 2/171 [3,15] | low | `defaults` | -0.052 | 4/250 [6,20] | low | -0.082 ± 0.096 |
| `pf7_pfcrt_aa_perm_global` | 3 | `shift_only` | +0.196 | 0/59 [0,7] | high | `defaults` | -0.048 | 0/107 [1,10] | low | -0.244 ± 0.160 |

## 5. Direction diagnostic (twins at tolerance level: twin MAF minus target MAF)

| Design | Data type | k | Eff | Tol twin-cols | Target MAF | Twin MAF | Signed MAF diff | z_shift (loose-base) | SE | Sign match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sarscov2_rbd_nt_perm_global` | viral_nt | 2 | 0.927 | 187780 | 0.163 | 0.163 | -0.0001 | -0.039 | 0.054 | yes |
| `sarscov2_rbd_nt_perm_global` | viral_nt | 3 | 0.879 | 90510 | 0.170 | 0.170 | +0.0004 | -0.008 | 0.035 | no |
| `sarscov2_rbd_nt_perm_clade` | viral_nt | 2 | 0.913 | 149462 | 0.174 | 0.173 | -0.0006 | -0.073 | 0.052 | yes |
| `sarscov2_rbd_nt_phylo` | viral_nt_phylo | 2 | 0.817 | 148242 | 0.092 | 0.092 | -0.0005 | +0.030 | 0.048 | no |
| `sarscov2_rbd_nt_phylo` | viral_nt_phylo | 3 | 0.616 | 4080 | 0.154 | 0.153 | -0.0018 | +0.105 | 0.077 | no |
| `sarscov2_rbd_aa_perm_global` | viral_aa | 2 | 0.975 | 263136 | 0.183 | 0.181 | -0.0018 | -0.003 | 0.052 | yes |
| `sarscov2_rbd_aa_perm_global` | viral_aa | 3 | 0.909 | 60624 | 0.190 | 0.190 | -0.0001 | -0.017 | 0.070 | yes |
| `sarscov2_rbd_aa_perm_clade` | viral_aa | 2 | 0.963 | 224270 | 0.191 | 0.190 | -0.0016 | -0.056 | 0.054 | yes |
| `sarscov2_rbd_aa_perm_clade` | viral_aa | 3 | 0.792 | 1707 | 0.230 | 0.233 | +0.0033 | +0.123 | 0.160 | yes |
| `sarscov2_rbd_aa_phylo` | viral_aa_phylo | 2 | 0.815 | 201340 | 0.101 | 0.097 | -0.0043 | +0.112 | 0.046 | no |
| `sarscov2_rbd_aa_phylo` | viral_aa_phylo | 3 | 0.769 | 9417 | 0.143 | 0.143 | +0.0005 | -0.092 | 0.071 | no |
| `pf7_csp_aa_perm_global` | pathogen_aa | 2 | 0.931 | 117134 | 0.176 | 0.176 | -0.0005 | +0.060 | 0.061 | no |
| `pf7_csp_aa_perm_global` | pathogen_aa | 3 | 0.965 | 29937 | 0.175 | 0.177 | +0.0017 | -0.101 | 0.083 | no |
| `pf7_csp_aa_perm_pop` | pathogen_aa | 2 | 0.929 | 115696 | 0.175 | 0.176 | +0.0008 | +0.074 | 0.065 | yes |
| `pf7_csp_aa_perm_pop` | pathogen_aa | 3 | 0.963 | 28650 | 0.178 | 0.177 | -0.0013 | -0.125 | 0.079 | yes |
| `pf7_csp_nt_perm_global` | pathogen_nt | 2 | 0.903 | 100432 | 0.126 | 0.125 | -0.0012 | +0.059 | 0.057 | no |
| `pf7_csp_nt_perm_global` | pathogen_nt | 3 | 0.936 | 64692 | 0.129 | 0.128 | -0.0011 | -0.019 | 0.047 | yes |
| `pf7_csp_nt_perm_pop` | pathogen_nt | 2 | 0.906 | 98514 | 0.127 | 0.126 | -0.0013 | -0.135 | 0.057 | yes |
| `pf7_csp_nt_perm_pop` | pathogen_nt | 3 | 0.929 | 49326 | 0.135 | 0.135 | -0.0001 | -0.062 | 0.049 | yes |
| `pf7_pfcrt_aa_perm_global` | pathogen_aa | 2 | 0.696 | 10868 | 0.150 | 0.145 | -0.0049 | -0.008 | 0.052 | yes |
| `pf7_pfcrt_aa_perm_global` | pathogen_aa | 3 | 0.234 | 921 | 0.086 | 0.095 | +0.0083 | -0.020 | 0.077 | no |
| `pf7_pfcrt_aa_perm_pop` | pathogen_aa | 2 | 0.710 | 11100 | 0.146 | 0.150 | +0.0033 | +0.080 | 0.051 | yes |
| `pf7_pfcrt_nt_perm_global` | pathogen_nt | 2 | 0.676 | 7418 | 0.155 | 0.150 | -0.0045 | +0.022 | 0.062 | no |
| `pf7_pfcrt_nt_perm_global` | pathogen_nt | 3 | 0.647 | 954 | 0.176 | 0.185 | +0.0091 | -0.157 | 0.173 | no |
| `mtb_rpoB_perm_global` | bacteria_bin | 2 | 0.307 | 13720 | 0.050 | 0.049 | -0.0007 | +0.103 | 0.038 | no |
| `mtb_rpoB_perm_lineage` | bacteria_bin | 2 | 0.278 | 10480 | 0.050 | 0.051 | +0.0011 | +0.021 | 0.034 | yes |
| `mtb_rpoB_perm_site` | bacteria_bin | 2 | 0.297 | 12382 | 0.052 | 0.052 | +0.0001 | -0.111 | 0.038 | no |

- Sign concordance overall: `14/27`, Pearson r=`-0.222` (p=`0.265`), Spearman rho=`-0.146` (p=`0.468`)
- k=2: `9/16`; k=3: `5/11`; |z_shift| > 2*SE only: `1/4`

## 6. Conclusions

**a. k = 3 under defaults — any null design anti-conservative (`high`)?** NO (0 high, 2 low, 9 within out of 11 tested gated null designs). Low: `sarscov2_rbd_nt_phylo`, `pf7_pfcrt_aa_perm_global`.

**b. k = 2 opt-in tail — reproduces HIVdb upward bias?** Across 16 tested gated null designs: high=0, low=0, within=16.

| Data type | high | low | within | +shift | -shift |
|---|---:|---:|---:|---:|---:|
| `bacteria_bin` | 0 | 0 | 3 | 2 | 1 |
| `pathogen_aa` | 0 | 0 | 4 | 3 | 1 |
| `pathogen_nt` | 0 | 0 | 3 | 2 | 1 |
| `viral_aa` | 0 | 0 | 2 | 0 | 2 |
| `viral_aa_phylo` | 0 | 0 | 1 | 1 | 0 |
| `viral_nt` | 0 | 0 | 2 | 0 | 2 |
| `viral_nt_phylo` | 0 | 0 | 1 | 1 | 0 |

**c. Does direction track data type, k, or signed MAF difference?** Signed MAF diff concordance: `14/27` overall (`1/4` for |z_shift| > 2*SE).

| Grouping | n | +shift | -shift | mean z_shift |
|---|---:|---:|---:|---:|
| `k=2` | 16 | 9 | 7 | +0.008 |
| `k=3` | 11 | 2 | 9 | -0.034 |
| `bacteria_bin` | 3 | 2 | 1 | +0.004 |
| `pathogen_aa` | 7 | 3 | 4 | -0.006 |
| `pathogen_nt` | 6 | 2 | 4 | -0.049 |
| `viral_aa` | 4 | 1 | 3 | +0.012 |
| `viral_aa_phylo` | 2 | 1 | 1 | +0.010 |
| `viral_nt` | 3 | 0 | 3 | -0.040 |
| `viral_nt_phylo` | 2 | 2 | 0 | +0.068 |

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
- `sarscov2_rbd_nt_perm_clade` (k=3 only): too few used targets at k=3 (mean found=0.04, used=0.40 < 1.0)
- `pf7_pfcrt_aa_perm_pop` (k=3 only): too few used targets at k=3 (mean found=0.01, used=0.45 < 1.0)
- `pf7_pfcrt_aa_real` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `pf7_pfcrt_nt_real` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_rpoB_perm_global` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.15 < 1.0)
- `mtb_rpoB_perm_lineage` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_rpoB_perm_site` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
- `mtb_rpoB_real` (k=3 only): too few used targets at k=3 (mean found=0.00, used=0.00 < 1.0)
