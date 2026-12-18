# Twins unification investigation (plan §21, owner request 2026-12-18)

Script `validation/twins_unify.py` --quick; 6 workers; 12.0 s; hgsse 0.1.0. Every number below is read from the JSON. Hypotheses, definitions and gates: the script's docstring (fixed before the runs).

Pivot self-test: windowed mid-p against the full support, max |Δ log p| 0.0 over 316 random tables (k = 2-4, M 30-1,500).

## H1: supply of twins against q^k

Joint shifts span+1 .. max(200, 2 span); per target the share of in-sequence shifts whose k columns are valid and within 0.1 MAF (measured), the product of the per-column pass rates (independence), mean per-column rate ^ k, and the validity / MAF parts.

| design | k | eligible (measured) | prod q_j | mean q ^ k | mean q | all valid | all MAF-matched |
|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | 0.003 | 0.003 | 0.004 | 0.246 | 1.000 | 0.003 |
| syn_rare_iid_L200 | 4 | 0.000 | 0.002 | 0.002 | 0.195 | 0.051 | 0.008 |
| g1k_EUR_cross | 4 | 0.021 | 0.018 | 0.019 | 0.362 | 1.000 | 0.021 |
| msa_null_3uyi | 2 | 0.170 | 0.170 | 0.173 | 0.414 | 0.937 | 0.172 |

## H2a: null g2 against candidate sparseness scalars

Random null tuples per data and k; quantile bins of each scalar pooled over k; collapse gap = n-weighted mean over bins (≥ 300 tuples per k) of the largest difference between orders in the bin's mean g2 / P(g2 > 3.84) / P(mid-p < 0.05). A scalar through which the margins act would give gaps near 0. Scalars: lneff = log(1 / sum 1/m_c), lmmin = log smallest fitted cell, lsd = log sd of the exact conditional null, lemin = log expected all-minor cell M prod MAF, lminmaf = log smallest MAF.

| data | scalar | bins | gap mean g2 | max gap mean g2 | gap P(g2>3.84) | gap P(mid-p<0.05) |
|---|---|---|---|---|---|---|
| iid_wide | lneff | 3 | 0.400 | 0.569 | 0.0591 | 0.0314 |
| iid_wide | lmmin | 4 | 0.255 | 0.500 | 0.0175 | 0.0134 |
| iid_wide | lsd | 4 | 0.310 | 0.389 | 0.0480 | 0.0164 |
| iid_wide | lemin | 4 | 0.411 | 0.684 | 0.0475 | 0.0066 |
| iid_wide | lminmaf | 4 | 0.155 | 0.298 | 0.0228 | 0.0194 |
| g1k_EUR_cross | lneff | 0 | n/a | n/a | n/a | n/a |
| g1k_EUR_cross | lmmin | 1 | 0.291 | 0.291 | 0.0696 | 0.0656 |
| g1k_EUR_cross | lsd | 0 | n/a | n/a | n/a | n/a |
| g1k_EUR_cross | lemin | 1 | 0.058 | 0.058 | 0.0210 | 0.0174 |
| g1k_EUR_cross | lminmaf | 0 | n/a | n/a | n/a | n/a |

Overall per order (unbinned):

| data | k | tuples | mean g2 | P(g2>3.84) | P(mid-p<0.05) |
|---|---|---|---|---|---|
| iid_wide | 2 | 1200 | 0.991 | 0.0425 | 0.0383 |
| iid_wide | 3 | 606 | 1.124 | 0.0528 | 0.0297 |
| iid_wide | 4 | 117 | 1.457 | 0.0427 | 0.0171 |
| g1k_EUR_cross | 2 | 1200 | 0.978 | 0.0483 | 0.0483 |
| g1k_EUR_cross | 3 | 579 | 1.122 | 0.0484 | 0.0259 |
| g1k_EUR_cross | 4 | 77 | 0.816 | 0.0000 | 0.0000 |

Curves, iid_wide, scalar lneff (bin: k: n, mean g2, P(g2>3.84)):

| log n_eff bin | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| -4.586..-2.196 | – | 80, 0.397, 0.037 | – |
| -2.196..-1.730 | – | 78, 1.105, 0.090 | – |
| -1.730..-1.214 | – | 92, 1.401, 0.022 | – |
| -1.214..-0.781 | 72, 0.866, 0.014 | 79, 1.142, 0.025 | – |
| -0.781..-0.347 | 82, 1.112, 0.024 | 63, 1.463, 0.095 | – |
| -0.347..0.049 | 93, 0.965, 0.022 | 60, 1.535, 0.117 | – |
| 0.049..0.465 | 112, 1.410, 0.062 | – | – |
| 0.465..0.853 | 119, 1.066, 0.092 | – | – |
| 0.853..1.328 | 127, 1.048, 0.055 | – | – |
| 1.328..1.938 | 132, 1.090, 0.061 | – | – |
| 1.938..2.883 | 151, 1.097, 0.046 | – | – |
| 2.883..4.133 | 161, 0.903, 0.037 | – | – |

Curves, g1k_EUR_cross, scalar lneff (bin: k: n, mean g2, P(g2>3.84)):

| log n_eff bin | k = 2 | k = 3 | k = 4 |
|---|---|---|---|
| -6.041..-1.527 | – | 102, 0.979, 0.029 | – |
| -1.527..-0.456 | – | 140, 1.223, 0.043 | – |
| -0.456..0.752 | – | 146, 1.226, 0.082 | – |
| 0.752..1.817 | – | 127, 0.994, 0.031 | – |
| 1.817..2.453 | 98, 1.191, 0.082 | – | – |
| 2.453..2.792 | 147, 0.975, 0.034 | – | – |
| 2.792..3.081 | 155, 0.944, 0.039 | – | – |
| 3.081..3.343 | 154, 0.976, 0.058 | – | – |
| 3.343..3.591 | 155, 0.965, 0.039 | – | – |
| 3.591..3.806 | 154, 0.817, 0.026 | – | – |
| 3.806..4.001 | 155, 0.994, 0.058 | – | – |
| 4.001..4.183 | 155, 1.010, 0.058 | – | – |

## H2b: what predicts a twin scoring above its target

Per target-twin pair (first sets of each design; twins of the loosened arm and of the prototype): OLS of y = 1[twin above target] (ties ½) on the signed twin − target difference in log n_eff or in summed MAF. Slope ± SE (R² × 1000).

| design | k | twins | pairs | g2 ~ Δlog n_eff | g2 ~ ΔMAF | fuzzy ~ Δlog n_eff | fuzzy ~ ΔMAF |
|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | ladder | 32000 | -0.032 ± 0.006 (1.0) | -0.248 ± 0.041 (1.1) | -0.002 ± 0.004 (0.0) | +0.011 ± 0.030 (0.0) |
| syn_k4cross | 4 | proto | 32000 | +0.254 ± 0.020 (4.8) | -0.153 ± 0.012 (5.0) | +0.017 ± 0.015 (0.0) | -0.005 ± 0.009 (0.0) |
| syn_rare_iid_L200 | 4 | ladder | 429 | -0.066 ± 0.020 (24.4) | -0.259 ± 0.078 (25.2) | +0.001 ± 0.014 (0.0) | -0.052 ± 0.055 (2.1) |
| syn_rare_iid_L200 | 4 | proto | 459 | -0.078 ± 0.019 (36.4) | -0.302 ± 0.072 (37.1) | -0.004 ± 0.013 (0.2) | -0.066 ± 0.051 (3.7) |
| g1k_EUR_cross | 4 | ladder | 32000 | +0.047 ± 0.002 (28.8) | -0.109 ± 0.023 (0.7) | +0.002 ± 0.001 (0.1) | -0.007 ± 0.013 (0.0) |
| g1k_EUR_cross | 4 | proto | 30943 | +0.072 ± 0.003 (18.4) | -0.027 ± 0.008 (0.4) | +0.001 ± 0.002 (0.0) | -0.002 ± 0.005 (0.0) |
| msa_null_3uyi | 2 | ladder | 6378 | +0.104 ± 0.014 (8.4) | +0.287 ± 0.045 (6.3) | +0.104 ± 0.014 (8.4) | +0.288 ± 0.045 (6.3) |
| msa_null_3uyi | 2 | proto | 6378 | +0.119 ± 0.028 (2.9) | +0.119 ± 0.067 (0.5) | +0.118 ± 0.028 (2.8) | +0.117 ± 0.067 (0.5) |

## H3: the same twins ranked on g2 and on the exact-conditional pivots

z_rank mean, rejections / sets (bold = outside the gate). Pivots: mid = −log two-sided mid-p, rand = randomised p, std = |(0 − E u) / sd u|. Δz = loosened − tight arm on the same targets (paired mean ± SE). Source a: per-tuple null exact up to sparseness / discreteness; b: sample-side dependence present. Exception: syn_long k = 2 targets are window pairs in LD (exchangeable with their twins, but the tested 2-way term is the LD, not a per-tuple null).

| design | k | src | gated | defaults g2 | defaults fuzzy | defaults mid | defaults rand | defaults std | loosening | Δz g2 | Δz fuzzy | Δz mid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | a | yes | -0.060, 1/20 | -0.022, 0/20 | -0.089, 0/20 | +0.119, 1/20 | -0.062, 1/20 | defaults → ladder | +0.145 ± 0.020 | +0.024 ± 0.014 | +0.072 ± 0.021 |
| syn_rare_iid_L200 | 4 | a | yes | **-0.425, 0/10 low** | -0.074, 0/10 | -0.142, 0/10 | **+0.184, 0/10 high** | **-0.715, 0/10 low** | defaults → ladder | -0.124 ± 0.523 | +0.094 ± 0.240 | +0.308 ± 0.432 |
| g1k_EUR_cross | 4 | a | yes | **+0.242, 2/20 high** | **-0.165, 0/20 low** | **-0.456, 1/20 low** | -0.017, 0/20 | **+0.789, 5/20 high** | defaults → ladder | +0.043 ± 0.047 | -0.003 ± 0.020 | -0.040 ± 0.036 |
| msa_null_3uyi | 2 | b | yes | **-0.243, 0/20 low** | **-0.248, 0/20 low** | **-0.247, 0/20 low** | **-0.250, 0/20 low** | **-0.254, 0/20 low** | shift → ladder | -0.172 ± 0.091 | -0.171 ± 0.091 | -0.168 ± 0.091 |

Tight and loosened arms:

| design | k | tight g2 | loose g2 | tight fuzzy | loose fuzzy | twins tight / loose | loose: targets with a twin outside 0.1 | median |Δ log n_eff| tight / loose |
|---|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | -0.060, 1/20 | +0.085, 1/20 | -0.022, 0/20 | +0.001, 0/20 | 7.93 / 8.00 | 2 % | 0.23 / 0.23 |
| syn_rare_iid_L200 | 4 | **-0.425, 0/10 low** | **-0.174, 2/20 low** | -0.074, 0/10 | +0.058, 1/20 | 0.02 / 0.54 | 96 % | 0.76 / 0.83 |
| g1k_EUR_cross | 4 | **+0.242, 2/20 high** | **+0.285, 2/20 high** | **-0.165, 0/20 low** | **-0.168, 0/20 low** | 7.84 / 8.00 | 6 % | 1.17 / 1.17 |
| msa_null_3uyi | 2 | **-0.243, 0/20 low** | **-0.414, 1/20 low** | **-0.248, 0/20 low** | **-0.419, 1/20 low** | 6.36 / 7.97 | 43 % | 0.09 / 0.14 |

## H4: one rule (prototype) against the current defaults

Prototype = fuzzy rank on the exact p, every eligible shift 1 ≤ |s| ≤ max(200, 2 span), the 8 nearest in log n_eff, no MAF tolerance and no widening. Defaults = `search="staged"`, `widen="auto"`, ranked on g2 (the library's z_rank).

| design | k | gated | defaults (g2) | prototype (fuzzy) | prototype twins on mid-p | prototype twins on g2 | twins / 8: defaults / proto | targets with none | median |Δ log n_eff| def / proto | proto twins with a column outside 0.1 MAF | proto median |shift| |
|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | yes | -0.060, 1/20 | -0.004, 0/20 | **+0.431, 1/20 high** | **-0.393, 0/20 low** | 7.93 / 8.00 | 0.0 / 0.0 % | 0.23 / 0.05 | 97 % | 140 |
| syn_rare_iid_L200 | 4 | yes | **-0.425, 0/10 low** | +0.029, 1/20 | **+0.271, 2/20 high** | **-0.184, 2/20 low** | 0.02 / 0.57 | 97.7 / 59.1 % | 0.76 / 0.86 | 96 % | 25 |
| g1k_EUR_cross | 4 | yes | **+0.242, 2/20 high** | -0.084, 0/20 | **+0.887, 6/20 high** | **-1.387, 0/20 low** | 7.84 / 7.74 | 0.0 / 0.1 % | 1.17 / 0.39 | 96 % | 137 |
| msa_null_3uyi | 2 | yes | **-0.243, 0/20 low** | **-0.299, 1/20 low** | **-0.298, 1/20 low** | **-0.292, 1/20 low** | 6.36 / 7.97 | 1.9 / 0.0 % | 0.09 / 0.05 | 49 % | 14 |

Two variants that keep the library's twin search and only change the rank statistic to the mid-p pivot: shift-only levels ×2..×16 at every k, and the tolerance ladder (shift-only, then MAF tolerance ×2, ×4) at every k.

| design | k | gated | defaults (g2) | defaults twins, none | shift-only all k (fuzzy) | twins, none | ladder all k (fuzzy) | twins, none |
|---|---|---|---|---|---|---|---|---|
| syn_k4cross | 4 | yes | -0.060, 1/20 | 7.93, 0.0 % | -0.022, 0/20 | 7.93, 0.0 % | +0.001, 0/20 | 8.00, 0.0 % |
| syn_rare_iid_L200 | 4 | yes | **-0.425, 0/10 low** | 0.02, 97.7 % | -0.074, 0/10 | 0.02, 97.7 % | +0.058, 1/20 | 0.54, 61.6 % |
| g1k_EUR_cross | 4 | yes | **+0.242, 2/20 high** | 7.84, 0.0 % | **-0.165, 0/20 low** | 7.84, 0.0 % | **-0.168, 0/20 low** | 8.00, 0.0 % |
| msa_null_3uyi | 2 | yes | **-0.243, 0/20 low** | 6.36, 1.9 % | **-0.248, 0/20 low** | 6.36, 1.9 % | **-0.419, 1/20 low** | 7.97, 0.0 % |

k = 4 with `widen=True` (the M7.10 levels):

| design | widen=True g2 | widen=True fuzzy | twins |
|---|---|---|---|
| syn_k4cross | **+0.262, 1/20 high** | -0.025, 0/20 | 8.00 |
| syn_rare_iid_L200 | **-0.174, 2/20 low** | +0.058, 1/20 | 0.54 |
| g1k_EUR_cross | **+0.485, 4/20 high** | +0.011, 1/20 | 7.99 |

By data family (gated designs): A = defaults ranked on g2, P = prototype ranked on the fuzzy / randomised pivot, S = the library's shift-only levels at every k ranked on the randomised pivot. Twins per valid, identifiable target.

| family | k | designs | pass A / P fuzzy / P rand / S rand | z_rank A / P rand / S rand | twins / 8: A / P / S |
|---|---|---|---|---|---|
| 1000G / coalescent / HGDP (a) | 4 | 1 | 0 / 1 / 1 / 1 | +0.24 / +0.01 / -0.02 | 7.8 / 7.7 / 7.8 |
| synthetic (a) | 4 | 2 | 1 / 2 / 2 / 1 | -0.43 to -0.06 / -0.01 to +0.10 / +0.12 to +0.18 | 0.0 to 7.9 / 0.6 to 8.0 / 0.0 to 7.9 |
| phylogeny nulls (b) | 2 | 1 | 0 / 0 / 0 / 0 | -0.24 / -0.30 / -0.25 | 6.4 / 8.0 / 6.4 |
| all gated |  | 4 | 1 / 3 / 3 / 2 |  |  |

Power (repro_twins_nearest gate 4 designs; share of sets with p_rank < 0.05):

| k | eps | targets | sets | defaults g2 | defaults fuzzy | defaults rand | defaults mid | proto fuzzy | proto mid | proto g2 | twins def / proto | gate (proto fuzzy ≥ 0.9 × defaults g2) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 0.03 | 60 | 40 | 0.600 | 0.625 | 0.600 | 0.600 | 0.600 | 0.650 | 0.650 | 8.00 / 8.00 | pass |
| 3 | 0.015 | 250 | 40 | 0.525 | 0.600 | 0.575 | 0.675 | 0.575 | 0.600 | 0.575 | 8.00 / 8.00 | pass |
| 4 | 0.03 | 15 | 40 | 0.625 | 0.650 | 0.650 | 0.675 | 0.700 | 0.675 | 0.700 | 8.00 / 8.00 | pass |

## Verdict numbers

```
{
 "h1": {
  "n": 4,
  "measured_over_independence_median": 0.9886158517964143,
  "measured_over_independence_q10_q90": [
   0.36049914176947734,
   1.1139597164114818
  ]
 },
 "h3": {
  "a_rows_with_g2_shift": 1,
  "a_rows_removed": 1,
  "b_rows_with_g2_shift": 0,
  "b_rows_removed": 0,
  "eur_k4_defaults": {
   "g2": 0.24162069487707366,
   "mid": -0.4555946150437025,
   "rand": -0.0174781571395606,
   "std": 0.789379372577645,
   "fuzzy": -0.16507379095749886,
   "fuzzy_within_005": false
  },
  "rows": [
   {
    "design": "syn_k4cross",
    "k": 4,
    "source": "a",
    "dz_g2": 0.14493924221743767,
    "se_g2": 0.020397743020703418,
    "dz_fuzzy": 0.023656868320667872,
    "se_fuzzy": 0.013682930356197547,
    "dz_mid": 0.07220281865637672,
    "se_mid": 0.02051502306657286,
    "g2_beyond_2se": true,
    "piv_within_2se": true,
    "piv_at_most_half": true
   },
   {
    "design": "syn_rare_iid_L200",
    "k": 4,
    "source": "a",
    "dz_g2": -0.12356646039342327,
    "se_g2": 0.5231437911829909,
    "dz_fuzzy": 0.09412493483679622,
    "se_fuzzy": 0.23964953298402364,
    "dz_mid": 0.3084649646045804,
    "se_mid": 0.43229299547697936,
    "g2_beyond_2se": false,
    "piv_within_2se": true,
    "piv_at_most_half": false
   },
   {
    "design": "g1k_EUR_cross",
    "k": 4,
    "source": "a",
    "dz_g2": 0.043195035025612796,
    "se_g2": 0.04707583875222866,
    "dz_fuzzy": -0.0026404512363487733,
    "se_fuzzy": 0.019968507948538865,
    "dz_mid": -0.04009429949847284,
    "se_mid": 0.0355049869812473,
    "g2_beyond_2se": false,
    "piv_within_2se": true,
    "piv_at_most_half": true
   },
   {
    "design": "msa_null_3uyi",
    "k": 2,
    "source": "b",
    "dz_g2": -0.17156186630019998,
    "se_g2": 0.09120595384594694,
    "dz_fuzzy": -0.17079335793404288,
    "se_fuzzy": 0.0913902814161379,
    "dz_mid": -0.16770350746934473,
    "se_mid": 0.09135159107888212,
    "g2_beyond_2se": false,
    "piv_within_2se": true,
    "piv_at_most_half": false
   }
  ]
 },
 "h4": {
  "proto": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "syn_rare_iid_L200 k=4",
    "g1k_EUR_cross k=4"
   ],
   "found_fail": [],
   "zero_fail": [
    "g1k_EUR_cross k=4"
   ],
   "power_fail": [],
   "supported": false
  },
  "shift_fuzzy": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "syn_rare_iid_L200 k=4"
   ],
   "found_fail": [],
   "zero_fail": [],
   "supported": true
  },
  "ladder_fuzzy": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "syn_rare_iid_L200 k=4"
   ],
   "found_fail": [],
   "zero_fail": [],
   "supported": true
  },
  "proto_rand": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "syn_rare_iid_L200 k=4",
    "g1k_EUR_cross k=4"
   ],
   "found_fail": [],
   "zero_fail": [
    "g1k_EUR_cross k=4"
   ],
   "power_fail": [],
   "supported": false
  },
  "shift_rand": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "g1k_EUR_cross k=4"
   ],
   "found_fail": [],
   "zero_fail": [],
   "supported": true
  },
  "ladder_rand": {
   "n": 4,
   "cal_fail_where_defaults_pass": [],
   "cal_pass_where_defaults_fail": [
    "syn_rare_iid_L200 k=4"
   ],
   "found_fail": [],
   "zero_fail": [],
   "supported": true
  }
 }
}
```
