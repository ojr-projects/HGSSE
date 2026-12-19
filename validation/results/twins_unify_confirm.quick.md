# Twins variant S: confirmatory run

Script `validation/twins_unify_confirm.py` --quick; 6 workers; 7.1 s; hgsse 0.1.0; set indices from 300000. Gates and engines: the script's docstring (committed before the runs). Every number is read from the JSON. A = defaults ranked on g2; R = default twins ranked on the randomised exact conditional p; S = shift-only levels at every k ranked on the randomised p; Sg = S's twins on g2; R16 / S16 = rank averaged over 16 draws. Cells: z_rank mean, sets with p < 0.05 / sets (bold = fails the gate; italic = degenerate).

## Verdicts

- **S**: G1 pass (fails 2 vs A 2; fails where A passes 1 [threshold 2, expected by noise 0.7]: syn_k4cross k=4; passes where A fails 1: syn_rare_iid_L200 k=3). G2 FAIL (literal primary: syn_k4cross k=4; confirmed: syn_k4cross k=4 (no confirmation run)). G3 pass (one-sided pass: k=2 A 0.550 S 0.550 (+0.000), k=3 A 0.500 S 0.525 (+0.025), k=4 A 0.675 S 0.700 (+0.025)).
- **R**: G1 FAIL (fails 3 vs A 2; fails where A passes 1 [threshold 2, expected by noise 0.7]: syn_k4cross k=4; passes where A fails 0: –). G2 FAIL (literal primary: syn_k4cross k=4; confirmed: syn_k4cross k=4 (no confirmation run)). G3 FAIL (one-sided pass: k=2 A 0.550 R 0.550 (+0.000), k=3 A 0.500 R 0.575 (+0.075), k=4 A 0.675 R 0.700 (+0.025)).
- Overall: S confirmed = False; R confirmed = False. Rows 3, gated 3 (0 from new designs); A degenerate (not gated): none.

## Per row (primary runs)

| design | k | design new? | targets | A | R | S | Sg | R16 | S16 | Δz S − A | twins A / S | % none A / S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| syn_rare_iid_L200 | 3 | old | 40 | **+0.294, 2/20 high** | **+0.235, 3/20 high** | +0.016, 2/20 | +0.126, 0/20 | +0.085, 2/20 | **+0.170, 0/20 high** | -0.278 ± 0.185 | 5.42 / 0.70 | 3.9 / 57.1 |
| msa_null_3uyi | 2 | old | 40 | **-0.308, 0/20 low** | **-0.305, 0/20 low** | **-0.320, 0/20 low** | **-0.308, 0/20 low** | **-0.306, 0/20 low** | **-0.306, 0/20 low** | -0.011 ± 0.009 | 6.56 / 6.56 | 1.0 / 1.0 |
| syn_k4cross | 4 | old | 200 | -0.129, 1/20 | **+0.218, 1/20 high** | **+0.218, 1/20 high** | -0.129, 1/20 | +0.054, 0/20 | +0.070, 0/20 | +0.347 ± 0.172 | 7.93 / 7.93 | 0.1 / 0.1 |

Passes per data family and k (gated rows):

| family | k | rows | A | R | S | Sg |
|---|---|---|---|---|---|---|
| phylogeny nulls (protein MSA) | 2 | 1 | 0 | 0 | 0 | 0 |
| synthetic | 3 | 1 | 0 | 0 | 1 | 1 |
| synthetic | 4 | 1 | 1 | 0 | 0 | 1 |
| all gated |  | 3 | 1 | 0 | 1 | 2 |

## G4 supply: flagged rows (S < half A's twins or > 10 points more with none)

| design | k | twins A | twins S | % none A | % none S |
|---|---|---|---|---|---|
| syn_rare_iid_L200 | 3 | 5.42 | 0.70 | 3.9 | 57.1 |

Power on the flagged rows with an XOR planted into every target (share of sets with z_rank > 1.645):

| design | k | eps | sets | A | R | S | Sg | twins A / S | targets still valid |
|---|---|---|---|---|---|---|---|---|---|
| syn_rare_iid_L200 | 3 | 0.01 | 4 | 1.000 | 1.000 | 0.750 | 0.250 | 5.71 / 0.66 | 100 % |
| syn_rare_iid_L200 | 3 | 0.03 | 4 | 1.000 | 1.000 | 0.750 | 1.000 | 5.71 / 0.63 | 100 % |

## G3 power (planted XOR, gate-4 designs)

| k | eps | targets | sets | A | R | S | Sg | twins A / S |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.03 | 60 | 40 | 0.550 | 0.550 | 0.550 | 0.550 | 8.00 / 8.00 |
| 3 | 0.015 | 250 | 40 | 0.500 | 0.575 | 0.525 | 0.500 | 8.00 / 8.00 |
| 4 | 0.03 | 15 | 40 | 0.675 | 0.700 | 0.700 | 0.675 | 8.00 / 8.00 |

## G5 seed stability

Per set, 20 independent draws of V; sd of z_rank across draws (mean over sets), P(two draws disagree on the 5 % decision), share of sets not unanimous; the same for the rank averaged over 16 draws; seconds per set for one draw / 16 draws (ranking only; the exact null is computed once).

| engine | set | sd z | P(disagree) | not unanimous | sd z (16) | P(disagree) (16) | not unanimous (16) | time 1 / 16 draws |
|---|---|---|---|---|---|---|---|---|
| S | power k=2 | 0.068 | 0.0050 | 0.050 | 0.018 | 0.0000 | 0.000 | 0.03 / 0.42 ms |
| S | power k=3 | 0.183 | 0.0776 | 0.300 | 0.043 | 0.0199 | 0.075 | 0.07 / 0.91 ms |
| S | power k=4 | 0.219 | 0.1279 | 0.375 | 0.059 | 0.0433 | 0.150 | 0.03 / 0.33 ms |
| R | power k=2 | 0.068 | 0.0025 | 0.025 | 0.017 | 0.0000 | 0.000 | 0.03 / 0.42 ms |
| R | power k=3 | 0.171 | 0.0708 | 0.275 | 0.045 | 0.0151 | 0.050 | 0.07 / 0.91 ms |
| R | power k=4 | 0.227 | 0.1146 | 0.350 | 0.057 | 0.0392 | 0.125 | 0.03 / 0.34 ms |

- S: instability material = True; averaging 16 below 0.005 on every headline set = False; gated rows passing: single draw 1, 16-draw average 1; averaging removes it (both) = False.
- R: instability material = True; averaging 16 below 0.005 on every headline set = False; gated rows passing: single draw 0, 16-draw average 2; averaging removes it (both) = False.

All rows:

| design | k | S sd z | S P(disagree) | S16 P(disagree) | R sd z | R P(disagree) |
|---|---|---|---|---|---|---|
| syn_rare_iid_L200 | 3 | 0.673 | 0.0895 | 0.0168 | 0.609 | 0.0982 |
| msa_null_3uyi | 2 | 0.016 | 0.0000 | 0.0000 | 0.016 | 0.0000 |
| syn_k4cross | 4 | 0.616 | 0.0463 | 0.0000 | 0.561 | 0.0616 |

## G6 cost (single thread; machine shared with another agent's benchmarks)

| MAF | M | k | g2 score µs/tuple | pivot µs/tuple | ratio | exact support median / max | sd u median | twins call s | pivot for its tuples s | pivot / call | fallback needed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| typical | 1000 | 2 | 0.4 | 26.1 | 61.5 | 180 / 493 | 5.7 | 0.006 | 0.011 | 193 % | yes |
| typical | 1000 | 4 | 1.4 | 30.0 | 21.3 | 8 / 67 | 0.9 | 0.011 | 0.008 | 70 % | no |
| worst | 1000 | 2 | 0.5 | 31.5 | 68.8 | 482 / 500 | 7.9 | 0.003 | 0.009 | 337 % | yes |
| worst | 1000 | 4 | 0.8 | 25.2 | 29.9 | 105 / 118 | 2.0 | 0.003 | 0.007 | 241 % | yes |

## Verdict numbers

```
{
 "rows_total": 3,
 "rows_gated": 3,
 "rows_new_design": 0,
 "degenerate_A": [],
 "G1_S": {
  "fails": 2,
  "fails_A": 2,
  "fail_where_A_passes": [
   "syn_k4cross k=4"
  ],
  "pass_where_A_fails": [
   "syn_rare_iid_L200 k=3"
  ],
  "threshold": 2,
  "expected_by_noise": 0.7499216637,
  "i": true,
  "ii": true,
  "pass": true
 },
 "G2_S": {
  "literal_primary": [
   "syn_k4cross k=4"
  ],
  "confirmed": [
   "syn_k4cross k=4 (no confirmation run)"
  ],
  "expected_by_noise_primary": 0.5695278813,
  "pass": false
 },
 "G1_R": {
  "fails": 3,
  "fails_A": 2,
  "fail_where_A_passes": [
   "syn_k4cross k=4"
  ],
  "pass_where_A_fails": [],
  "threshold": 2,
  "expected_by_noise": 0.7499216637,
  "i": false,
  "ii": true,
  "pass": false
 },
 "G2_R": {
  "literal_primary": [
   "syn_k4cross k=4"
  ],
  "confirmed": [
   "syn_k4cross k=4 (no confirmation run)"
  ],
  "expected_by_noise_primary": 0.5695278813,
  "pass": false
 },
 "confirm_rows": [],
 "G3": {
  "S": {
   "rows": [
    {
     "k": 2,
     "A": 0.55,
     "E": 0.55,
     "diff": 0.0,
     "within": true,
     "not_lower": true
    },
    {
     "k": 3,
     "A": 0.5,
     "E": 0.525,
     "diff": 0.025000000000000022,
     "within": true,
     "not_lower": true
    },
    {
     "k": 4,
     "A": 0.675,
     "E": 0.7,
     "diff": 0.02499999999999991,
     "within": true,
     "not_lower": true
    }
   ],
   "pass": true,
   "pass_one_sided": true,
   "fails_only_upside": false
  },
  "R": {
   "rows": [
    {
     "k": 2,
     "A": 0.55,
     "E": 0.55,
     "diff": 0.0,
     "within": true,
     "not_lower": true
    },
    {
     "k": 3,
     "A": 0.5,
     "E": 0.575,
     "diff": 0.07499999999999996,
     "within": false,
     "not_lower": true
    },
    {
     "k": 4,
     "A": 0.675,
     "E": 0.7,
     "diff": 0.02499999999999991,
     "within": true,
     "not_lower": true
    }
   ],
   "pass": false,
   "pass_one_sided": true,
   "fails_only_upside": true
  }
 },
 "G4_flagged": [
  "syn_rare_iid_L200 k=3"
 ],
 "G4_planted": [
  {
   "design": "syn_rare_iid_L200",
   "k": 3,
   "eps": 0.01,
   "power": {
    "A": 1.0,
    "R": 1.0,
    "S": 0.75,
    "Sg": 0.25
   },
   "twins_A": 5.705760796221322,
   "twins_S": 0.6552800269905533,
   "targets_still_valid": 1.0
  },
  {
   "design": "syn_rare_iid_L200",
   "k": 3,
   "eps": 0.03,
   "power": {
    "A": 1.0,
    "R": 1.0,
    "S": 0.75,
    "Sg": 1.0
   },
   "twins_A": 5.706756756756757,
   "twins_S": 0.6287162162162162,
   "targets_still_valid": 1.0
  }
 ],
 "G5": {
  "S": {
   "headline": [
    {
     "row": "power k=2",
     "sd_z": 0.06759552221143102,
     "p_disagree": 0.005000000000000002,
     "not_unanimous": 0.05,
     "sd_z16": 0.01761348898435287,
     "p_disagree16": 0.0,
     "not_unanimous16": 0.0,
     "sec_single": 3.3994128580161485e-05,
     "sec_avg16": 0.0004243901251538773
    },
    {
     "row": "power k=3",
     "sd_z": 0.18333668498650219,
     "p_disagree": 0.07763157894736841,
     "not_unanimous": 0.3,
     "sd_z16": 0.042994395049916076,
     "p_disagree16": 0.019868421052631573,
     "not_unanimous16": 0.075,
     "sec_single": 6.57272761600325e-05,
     "sec_avg16": 0.0009141983176959911
    },
    {
     "row": "power k=4",
     "sd_z": 0.2189767358413673,
     "p_disagree": 0.12789473684210526,
     "not_unanimous": 0.375,
     "sd_z16": 0.059132416193190984,
     "p_disagree16": 0.04328947368421053,
     "not_unanimous16": 0.15,
     "sec_single": 2.8765473662133445e-05,
     "sec_avg16": 0.00033368851502018514
    }
   ],
   "material": true,
   "avg16_below_0005": false,
   "avg16_row_passes": 1,
   "single_row_passes": 1,
   "avg16_removes": false
  },
  "R": {
   "headline": [
    {
     "row": "power k=2",
     "sd_z": 0.06808843678803618,
     "p_disagree": 0.0025000000000000022,
     "not_unanimous": 0.025,
     "sd_z16": 0.016804512418533014,
     "p_disagree16": 0.0,
     "not_unanimous16": 0.0,
     "sec_single": 3.3962297329708236e-05,
     "sec_avg16": 0.00041615772503973854
    },
    {
     "row": "power k=3",
     "sd_z": 0.17057585357096067,
     "p_disagree": 0.07078947368421054,
     "not_unanimous": 0.275,
     "sd_z16": 0.044625869091597034,
     "p_disagree16": 0.015131578947368418,
     "not_unanimous16": 0.05,
     "sec_single": 6.633785375925073e-05,
     "sec_avg16": 0.0009098999426350928
    },
    {
     "row": "power k=4",
     "sd_z": 0.2267158472776138,
     "p_disagree": 0.11460526315789474,
     "not_unanimous": 0.35,
     "sd_z16": 0.057072055183665885,
     "p_disagree16": 0.03921052631578948,
     "not_unanimous16": 0.125,
     "sec_single": 2.9296788734427534e-05,
     "sec_avg16": 0.00033752368008208575
    }
   ],
   "material": true,
   "avg16_below_0005": false,
   "avg16_row_passes": 2,
   "single_row_passes": 0,
   "avg16_removes": false
  }
 },
 "G6": {
  "fallback_needed": true,
  "worst_pivot_over_call": 3.369344626125782,
  "worst_pivot_us_per_tuple": 31.526369984931083
 },
 "overall_S_confirmed": false,
 "overall_R_confirmed": false
}
```
