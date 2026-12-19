# M11: fast exact stratified p and the conditional score (validation/strata_m11.py)

Generated 2026-12-19 12:28; mode quick; load average at start 5.755859375.

## P1a agreement (tilted vs convolution)

200 tables (k = 2..6, S = 2..100; drawn 501, convolution feasible <= 3e+06 pair terms): max |Δlog10 p| 6.82e-13, median 0.0e+00; fallbacks 0; min log10 p -2024.9 (8 below 1e-300, 7 below 1e-308); largest proven bound (ln p) 7.0e-12.

| p range | n | max error | median |
|---|---|---|---|
| p > 1e-2 | 96 | 6.2e-15 | 0.0e+00 |
| 1e-2 .. 1e-12 | 36 | 8.9e-15 | 0.0e+00 |
| 1e-12 .. 1e-100 | 47 | 2.8e-14 | 0.0e+00 |
| 1e-100 .. 1e-300 | 13 | 8.5e-14 | 0.0e+00 |
| < 1e-300 | 1 | 1.1e-13 | 1.1e-13 |
| < 1e-308 (underflow) | 7 | 6.8e-13 | 1.1e-13 |

| k | n | max error |
|---|---|---|
| 2 | 76 | 6.8e-13 |
| 3 | 55 | 1.1e-13 |
| 4 | 31 | 1.4e-14 |
| 5 | 20 | 1.1e-13 |
| 6 | 18 | 1.1e-13 |

Python reference (small tables): n 30, max |Δ| 4.5e-12.

Large M (convolution infeasible): engine vs an independent linear-space numpy convolution, and the audit's Python prototype on the same tables.

| k | M | S | planted | engine | method | linear check | |Δ| | audit prototype |
|---|---|---|---|---|---|---|---|---|
| 2 | 100,000 | 10 | True | -9.34862881 | tilted | -9.34862881 | 7.1e-12 | -9.3486 |

## P1b below the switch

300 / 300 tables below 1e+06 predicted pair terms bit-identical to the convolution (59 drawn tables above it used the tilted computation).

## Switch threshold (measured)

| pair terms | n | convolution ms | tilted ms | tilted faster |
|---|---|---|---|---|
| 1e+03–1e+04 | 29 | 0.033 | 0.027 | 59 % |
| 1e+04–3e+04 | 14 | 0.153 | 0.091 | 86 % |
| 3e+04–1e+05 | 15 | 0.290 | 0.080 | 100 % |
| 1e+05–3e+05 | 12 | 0.849 | 0.234 | 92 % |
| 3e+05–1e+06 | 6 | 3.184 | 0.151 | 100 % |
| 1e+06–3e+06 | 8 | 7.913 | 0.315 | 100 % |
| 3e+06–1e+07 | 3 | 33.967 | 0.893 | 100 % |
| 1e+07–2e+07 | 4 | 67.395 | 1.228 | 100 % |

## P1c cost per hit table (single thread, median of 3)

Before = the convolution (measured where its model predicts <= the cap, else the audit's cost model 9.2 ns per pair term + lgamma terms); after = automatic.

| k | M | S | alleles | effect | before | after | method | log10 p |
|---|---|---|---|---|---|---|---|---|
| 2 | 5,000 | 2 | balanced | null | 8.58 ms | 0.03 ms | tilted | -0.13 |
| 2 | 5,000 | 2 | balanced | planted | 7.91 ms | 0.12 ms | tilted | -7.76 |
| 2 | 5,000 | 2 | rare | null | 0.08 ms | 0.09 ms | convolution | -0.27 |
| 2 | 5,000 | 2 | rare | planted | 0.08 ms | 0.09 ms | convolution | -101.41 |
| 2 | 5,000 | 10 | balanced | null | 10.38 ms | 0.11 ms | tilted | -0.46 |
| 2 | 5,000 | 10 | balanced | planted | 10.67 ms | 0.24 ms | tilted | -11.40 |
| 2 | 5,000 | 10 | rare | null | 0.16 ms | 0.18 ms | convolution | -0.98 |
| 2 | 5,000 | 10 | rare | planted | 0.16 ms | 0.16 ms | convolution | -86.21 |
| 2 | 20,000 | 2 | balanced | null | 193.37 ms | 0.08 ms | tilted | -0.13 |
| 2 | 20,000 | 2 | balanced | planted | 196.94 ms | 0.29 ms | tilted | -7.82 |
| 2 | 20,000 | 2 | rare | null | 1.00 ms | 1.99 ms | convolution | -0.39 |
| 2 | 20,000 | 2 | rare | planted | 1.00 ms | 0.99 ms | convolution | -127.43 |
| 2 | 20,000 | 10 | balanced | null | 300.22 ms | 0.18 ms | tilted | -0.50 |
| 2 | 20,000 | 10 | balanced | planted | 292.41 ms | 1.22 ms | tilted | -11.60 |
| 2 | 20,000 | 10 | rare | null | 1.54 ms | 1.60 ms | convolution | -0.26 |
| 2 | 20,000 | 10 | rare | planted | 1.48 ms | 1.56 ms | convolution | -124.69 |
| 3 | 5,000 | 2 | balanced | null | 2.10 ms | 2.08 ms | convolution | -0.09 |
| 3 | 5,000 | 2 | balanced | planted | 3.02 ms | 2.98 ms | convolution | -9.32 |
| 3 | 5,000 | 2 | rare | null | 0.00 ms | 0.00 ms | convolution | 0.00 |
| 3 | 5,000 | 2 | rare | planted | 0.00 ms | 0.00 ms | convolution | -5.81 |
| 3 | 5,000 | 10 | balanced | null | 4.04 ms | 4.00 ms | convolution | -0.24 |
| 3 | 5,000 | 10 | balanced | planted | 2.16 ms | 2.57 ms | convolution | -7.18 |
| 3 | 5,000 | 10 | rare | null | 0.00 ms | 0.00 ms | convolution | 0.00 |
| 3 | 5,000 | 10 | rare | planted | 0.00 ms | 0.00 ms | convolution | -4.01 |
| 3 | 20,000 | 2 | balanced | null | 47.79 ms | 0.05 ms | tilted | -0.13 |
| 3 | 20,000 | 2 | balanced | planted | 42.18 ms | 0.20 ms | tilted | -9.63 |
| 3 | 20,000 | 2 | rare | null | 0.01 ms | 0.01 ms | convolution | -0.36 |
| 3 | 20,000 | 2 | rare | planted | 0.01 ms | 0.01 ms | convolution | -78.66 |
| 3 | 20,000 | 10 | balanced | null | 60.89 ms | 0.11 ms | tilted | -0.29 |
| 3 | 20,000 | 10 | balanced | planted | 78.68 ms | 0.48 ms | tilted | -10.55 |
| 3 | 20,000 | 10 | rare | null | 0.01 ms | 0.01 ms | convolution | -0.19 |
| 3 | 20,000 | 10 | rare | planted | 0.01 ms | 0.01 ms | convolution | -40.60 |

## P1d thousands of strata

Compared with the convolution on 12 designs: max |Δ| 1.2789769243681803e-13; fallbacks 0.

| S | k | M_h | effect | after | method | convolution | |Δ| | log10 p |
|---|---|---|---|---|---|---|---|---|
| 1000 | 2 | 20 | null | 1.4 ms | tilted | 51 ms | 4.9e-14 | -0.49 |
| 1000 | 2 | 20 | mid | 6.1 ms | tilted | 61 ms | 0.0e+00 | -59.00 |
| 1000 | 2 | 50 | null | 2.3 ms | tilted | (pairs 7.0e+07) | – | -0.79 |
| 1000 | 2 | 50 | mid | 6.3 ms | tilted | (pairs 6.6e+07) | – | -32.08 |
| 1000 | 2 | 200 | null | 6.0 ms | tilted | (pairs 1.0e+09) | – | -0.05 |
| 1000 | 2 | 200 | mid | 25.9 ms | tilted | (pairs 1.1e+09) | – | -8.44 |
| 1000 | 3 | 20 | null | 2.0 ms | convolution | 2 ms | 0.0e+00 | -0.61 |
| 1000 | 3 | 20 | mid | 1.8 ms | convolution | 2 ms | 0.0e+00 | -40.15 |
| 1000 | 3 | 50 | null | 1.2 ms | tilted | 18 ms | 2.5e-14 | -0.30 |
| 1000 | 3 | 50 | mid | 3.1 ms | tilted | 19 ms | 4.3e-14 | -72.29 |
| 1000 | 3 | 200 | null | 2.8 ms | tilted | (pairs 8.2e+07) | – | -0.68 |
| 1000 | 3 | 200 | mid | 10.2 ms | tilted | (pairs 8.0e+07) | – | -30.01 |
| 1000 | 4 | 20 | null | 0.0 ms | convolution | 0 ms | 0.0e+00 | 0.00 |
| 1000 | 4 | 20 | mid | 0.0 ms | convolution | 0 ms | 0.0e+00 | -1.48 |
| 1000 | 4 | 50 | null | 0.5 ms | convolution | 1 ms | 0.0e+00 | -1.09 |
| 1000 | 4 | 50 | mid | 0.4 ms | convolution | 0 ms | 0.0e+00 | -25.23 |
| 1000 | 4 | 200 | null | 1.7 ms | tilted | 20 ms | 0.0e+00 | -0.15 |
| 1000 | 4 | 200 | mid | 4.2 ms | tilted | 25 ms | 1.3e-13 | -90.36 |

## P2a

z_score vs the audit statistic (z = −audit z): max |Δ| 8.7e-12; vs reference.conditional_score_stratified (z and log10 p, 47 tables): 2.8e-13; mfc vs reference.mean_min_fitted_cell: 4.2e-13.

## P2b null calibration (engine columns, the audit's Q3 grid and seeds)

Rejection at nominal 5 % and 0.1 % pooled by candidate mfc bin (g2_common χ²₁ / score (all candidates) / exact; 'score n_inf ≥ 3': the score where the library reports it).

| k | mfc | n | g2_common | score | exact | g2c 0.1 % | score 0.1 % | exact 0.1 % | score n_inf ≥ 3 (n): 5 % / 0.1 % |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1–2 | 239 | 8.8 % | 9.2 % | 7.5 % | 0.42 % | 0.42 % | 0.00 % | (239) 9.2 % / 0.42 % |
| 2 | 2–3 | 247 | 4.5 % | 4.5 % | 3.6 % | 0.00 % | 0.00 % | 0.00 % | (247) 4.5 % / 0.00 % |
| 2 | 3–5 | 307 | 4.6 % | 4.6 % | 4.6 % | 0.00 % | 0.00 % | 0.00 % | (307) 4.6 % / 0.00 % |
| 2 | 5–8 | 225 | 4.9 % | 4.9 % | 4.4 % | 1.78 % | 1.78 % | 1.78 % | (225) 4.9 % / 1.78 % |
| 2 | 8–∞ | 507 | 5.1 % | 5.1 % | 4.9 % | 0.00 % | 0.00 % | 0.00 % | (507) 5.1 % / 0.00 % |
| 4 | 0–0.5 | 559 | 21.1 % | 5.4 % | 1.4 % | 2.33 % | 0.72 % | 0.00 % | (242) 2.9 % / 0.00 % |
| 4 | 0.5–1 | 423 | 7.6 % | 4.0 % | 2.4 % | 0.24 % | 0.24 % | 0.00 % | (365) 3.8 % / 0.00 % |
| 4 | 1–2 | 467 | 7.1 % | 5.4 % | 4.1 % | 0.43 % | 0.21 % | 0.00 % | (426) 4.9 % / 0.23 % |

Score without the NaN rule, by number of informative strata (pooled):

| k | n_inf | n | score 5 % | score 0.1 % | g2c 5 % | g2c 0.1 % | exact 5 % | exact 0.1 % |
|---|---|---|---|---|---|---|---|---|
| 2 | 5–9 | 723 | 6.1 % | 0.14 % | 5.8 % | 0.14 % | 5.0 % | 0.14 % |
| 2 | 10–∞ | 800 | 5.6 % | 0.50 % | 5.6 % | 0.50 % | 5.2 % | 0.38 % |
| 4 | 1–1 | 228 | 8.3 % | 1.75 % | 24.6 % | 0.88 % | 1.3 % | 0.00 % |
| 4 | 3–4 | 426 | 3.5 % | 0.00 % | 7.5 % | 0.23 % | 2.6 % | 0.00 % |
| 4 | 5–9 | 460 | 4.8 % | 0.43 % | 8.7 % | 1.52 % | 4.1 % | 0.22 % |
| 4 | 10–∞ | 585 | 4.3 % | 0.00 % | 6.5 % | 0.34 % | 3.4 % | 0.00 % |

Real founders (cross-chromosome tuples):

| strata | k | testable | mfc | flagged | g2c 5 % (λ_q95) | score 5 % (λ_q95) | exact 5 % |
|---|---|---|---|---|---|---|---|
| 1kG_founders_pop26_crosschr | 4 | 386 | 0.69 | 100 % | 7.5 % (1.14) | 3.1 % (0.84) | 2.1 % |
| 1kG_founders_super5_crosschr | 4 | 390 | 3.49 | 41 % | 5.6 % (1.06) | 4.9 % (0.99) | 4.6 % |

Grid cells (rejection at 5 %):

| k | S | M_s | MAF | testable | mfc | g2c | score | exact | flagged |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 5 | 40 | wide | 400 | 2.83 | 6.5 | 7.0 | 4.8 | 0 % |
| 2 | 5 | 200 | wide | 400 | 9.21 | 5.0 | 4.8 | 4.8 | 0 % |
| 2 | 25 | 40 | wide | 400 | 2.39 | 6.2 | 6.2 | 5.8 | 0 % |
| 2 | 25 | 200 | wide | 400 | 13.62 | 5.0 | 5.0 | 4.8 | 0 % |
| 4 | 5 | 40 | wide | 90 | 0.37 | 27.8 | 5.6 | 0.0 | 100 % |
| 4 | 5 | 200 | wide | 380 | 0.94 | 8.7 | 5.3 | 2.4 | 95 % |
| 4 | 25 | 40 | wide | 252 | 0.34 | 25.8 | 5.6 | 1.6 | 100 % |
| 4 | 25 | 200 | wide | 400 | 1.30 | 8.2 | 5.8 | 4.5 | 98 % |

## P2c small p (rate / nominal; 95 % Clopper–Pearson interval of the rate)

| k | S | M_s | n | mfc | n_inf | level | g2_common | score | exact |
|---|---|---|---|---|---|---|---|---|---|
| 4 | 10 | 100 | 30,440 | 0.48 | 3 | 0.01 | 4.43× (1349; 4.20–4.67) | 1.30× (397; 1.18–1.44) | 0.32× (96; 0.26–0.38) |
| 4 | 10 | 100 | 30,440 | 0.48 | 3 | 0.001 | 8.15× (248; 7.17–9.22) | 2.92× (89; 2.35–3.60) | 0.33× (10; 0.16–0.60) |
| 4 | 10 | 100 | 30,440 | 0.48 | 3 | 0.0001 | 13.14× (40; 9.39–17.89) | 13.14× (40; 9.39–17.89) | 0.33× (1; 0.01–1.83) |
| 4 | 10 | 100 | 30,440 | 0.48 | 3 | 1e-05 | 19.71× (6; 7.23–42.90) | 85.41× (26; 55.80–125.13) | 0.00× (0; 0.00–12.12) |
| 3 | 2 | 200 | 39,658 | 3.45 | 2 | 0.01 | 1.37× (545; 1.26–1.49) | 0.96× (379; 0.86–1.06) | 0.56× (223; 0.49–0.64) |
| 3 | 2 | 200 | 39,658 | 3.45 | 2 | 0.001 | 1.61× (64; 1.24–2.06) | 0.96× (38; 0.68–1.31) | 0.48× (19; 0.29–0.75) |
| 3 | 2 | 200 | 39,658 | 3.45 | 2 | 0.0001 | 1.01× (4; 0.27–2.58) | 0.25× (1; 0.01–1.40) | 0.25× (1; 0.01–1.40) |
| 3 | 2 | 200 | 39,658 | 3.45 | 2 | 1e-05 | 2.52× (1; 0.06–14.05) | 2.52× (1; 0.06–14.05) | 2.52× (1; 0.06–14.05) |

## P2d the sparse_strata flag

Candidate level (pooled (k, mfc) bins; bad = g2_common rejects > 6 % at 5 %):

| flag: mfc < | k ≥ | flagged | false alarm | miss |
|---|---|---|---|---|
| 1.0 | 2 | 33 % | 20 % | 53 % |
| 1.0 | 3 | 33 % | 20 % | 53 % |
| 1.5 | 2 | 47 % | 35 % | 59 % |
| 1.5 | 3 | 43 % | 39 % | 62 % |
| 2.0 | 2 | 56 % | 30 % | 50 % |
| 2.0 | 3 | 48 % | 34 % | 57 % |
| 3.0 | 2 | 69 % | 36 % | 56 % |
| 3.0 | 3 | 52 % | 32 % | 54 % |
| 4.0 | 2 | 74 % | 34 % | 48 % |
| 4.0 | 3 | 52 % | 32 % | 54 % |
| 5.0 | 2 | 79 % | 38 % | 59 % |
| 5.0 | 3 | 52 % | 32 % | 54 % |

Cell level (audit rule: bad when rejection > 6 % or λ_q95 > 1.1; flagged when the cell's median mfc is below the threshold and k ≥ 3):

| median mfc < | cells | bad | bad at k = 2 | false alarm | miss |
|---|---|---|---|---|---|
| 1.0 | 10 | 7 | 2 | 0 % | 43 % |
| 2.0 | 10 | 7 | 2 | 0 % | 29 % |
| 3.0 | 10 | 7 | 2 | 0 % | 29 % |
| 5.0 | 10 | 7 | 2 | 17 % | 29 % |

## Added annotation cost (single thread)

| k | S | M_s | annotate (exact=False) | with exact | conditional score alone |
|---|---|---|---|---|---|
| 3 | 25 | 50 | 24.9 µs | 39.0 µs | 8.5 µs |
| 4 | 10 | 100 | 6.7 µs | 9.1 µs | 2.6 µs |
| 2 | 5 | 400 | 38.4 µs | 470.0 µs | 16.6 µs |
| 3 | 2 | 5000 | 21.5 µs | 934.1 µs | 18.8 µs |
