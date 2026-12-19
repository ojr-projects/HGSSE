# Allocator planning time (merged)

`validation/allocator_plan_time.py` --merge validation/cache/m8c/g1_m8.json,validation/cache/m8c/g1_m8b.json,validation/cache/m8c/g1_m8c.json,validation/cache/m8c/single_v3.json,validation/cache/m8c/g4_default.json,validation/cache/m8c/g4_auto.json --out validation/results/allocator_plan_time; threads 12; n = cold repeats per row (median and range over them); machine shared with other jobs (load average 6-65 during M8c; see the M8c progress log).

| code | arm | device | bench_seconds | planned | n | median (s) | range (s) | / 30 s | / 2 min | / 10 min |
|---|---|---|---|---|---|---|---|---|---|---|
| M8 reference | EUR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 3.5 | 3.2–4.1 | 0.12 | 0.03 | 0.006 |
| M8 reference | EUR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 4.1 | 4.1–4.6 | 0.14 | 0.03 | 0.007 |
| M8 reference | AFR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 3.6 | 3.6–3.6 | 0.12 | 0.03 | 0.006 |
| M8 reference | AFR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 5.1 | 5.1–5.6 | 0.17 | 0.04 | 0.009 |
| M8 reference | FOUNDERS | cpu | 0.1 | ladder (8 budgets) | 3 | 14.5 | 14.2–14.5 | 0.48 | 0.12 | 0.024 |
| M8 reference | FOUNDERS | cuda | 0.1 | ladder (8 budgets) | 3 | 42.5 | 42.5–43.1 | 1.42 | 0.35 | 0.071 |
| M8 reference | FOUNDERS_B1 | cpu | 1.0 | ladder (8 budgets) | 3 | 72.4 | 70.7–73.4 | 2.41 | 0.60 | 0.121 |
| M8b reference | EUR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 7.3 | 7.2–7.5 | 0.24 | 0.06 | 0.012 |
| M8b reference | EUR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 4.4 | 4.1–4.5 | 0.15 | 0.04 | 0.007 |
| M8b reference | AFR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 8.9 | 7.8–12.2 | 0.30 | 0.07 | 0.015 |
| M8b reference | AFR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 6.8 | 6.1–6.8 | 0.23 | 0.06 | 0.011 |
| M8b reference | FOUNDERS | cpu | 0.1 | ladder (8 budgets) | 3 | 46.5 | 43.7–48.6 | 1.55 | 0.39 | 0.077 |
| M8b reference | FOUNDERS | cuda | 0.1 | ladder (8 budgets) | 3 | 47.5 | 43.8–48.6 | 1.58 | 0.40 | 0.079 |
| M8b reference | FOUNDERS_B1 | cpu | 1.0 | ladder (8 budgets) | 3 | 189.9 | 166.9–205.0 | 6.33 | 1.58 | 0.317 |
| M8c final | EUR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 4.6 | 4.4–4.9 | 0.15 | 0.04 | 0.008 |
| M8c final | EUR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 3.8 | 3.7–4.1 | 0.13 | 0.03 | 0.006 |
| M8c final | AFR_F | cpu | 0.1 | ladder (8 budgets) | 3 | 4.4 | 4.1–6.7 | 0.15 | 0.04 | 0.007 |
| M8c final | AFR_F | cuda | 0.1 | ladder (8 budgets) | 3 | 4.8 | 4.8–5.4 | 0.16 | 0.04 | 0.008 |
| M8c final | FOUNDERS | cpu | 0.1 | ladder (8 budgets) | 3 | 14.4 | 14.3–14.5 | 0.48 | 0.12 | 0.024 |
| M8c final | FOUNDERS | cuda | 0.1 | ladder (8 budgets) | 3 | 29.2 | 29.1–29.7 | 0.97 | 0.24 | 0.049 |
| M8c final | FOUNDERS_B1 | cpu | 1.0 | ladder (8 budgets) | 3 | 87.0 | 85.5–87.1 | 2.90 | 0.73 | 0.145 |
| M8c, one allocate per budget | EUR_F | cpu | 0.1 | allocate(30 s) | 1 | 4.6 | 4.6–4.6 | 0.15 | 0.04 | 0.008 |
| M8c, one allocate per budget | EUR_F | cpu | 0.1 | allocate(120 s) | 1 | 4.4 | 4.4–4.4 | 0.15 | 0.04 | 0.007 |
| M8c, one allocate per budget | EUR_F | cpu | 0.1 | allocate(600 s) | 1 | 4.3 | 4.3–4.3 | 0.14 | 0.04 | 0.007 |
| M8c, one allocate per budget | EUR_F | cuda | 0.1 | allocate(30 s) | 1 | 4.1 | 4.1–4.1 | 0.14 | 0.03 | 0.007 |
| M8c, one allocate per budget | EUR_F | cuda | 0.1 | allocate(120 s) | 1 | 3.7 | 3.7–3.7 | 0.12 | 0.03 | 0.006 |
| M8c, one allocate per budget | EUR_F | cuda | 0.1 | allocate(600 s) | 1 | 3.8 | 3.8–3.8 | 0.13 | 0.03 | 0.006 |
| M8c, one allocate per budget | AFR_F | cpu | 0.1 | allocate(30 s) | 1 | 4.5 | 4.5–4.5 | 0.15 | 0.04 | 0.007 |
| M8c, one allocate per budget | AFR_F | cpu | 0.1 | allocate(120 s) | 1 | 4.0 | 4.0–4.0 | 0.13 | 0.03 | 0.007 |
| M8c, one allocate per budget | AFR_F | cpu | 0.1 | allocate(600 s) | 1 | 4.1 | 4.1–4.1 | 0.14 | 0.03 | 0.007 |
| M8c, one allocate per budget | AFR_F | cuda | 0.1 | allocate(30 s) | 1 | 5.4 | 5.4–5.4 | 0.18 | 0.04 | 0.009 |
| M8c, one allocate per budget | AFR_F | cuda | 0.1 | allocate(120 s) | 1 | 4.8 | 4.8–4.8 | 0.16 | 0.04 | 0.008 |
| M8c, one allocate per budget | AFR_F | cuda | 0.1 | allocate(600 s) | 1 | 4.9 | 4.9–4.9 | 0.16 | 0.04 | 0.008 |
| M8c, one allocate per budget | FOUNDERS | cpu | 0.1 | allocate(30 s) | 1 | 14.9 | 14.9–14.9 | 0.50 | 0.12 | 0.025 |
| M8c, one allocate per budget | FOUNDERS | cpu | 0.1 | allocate(120 s) | 1 | 14.6 | 14.6–14.6 | 0.49 | 0.12 | 0.024 |
| M8c, one allocate per budget | FOUNDERS | cpu | 0.1 | allocate(600 s) | 1 | 14.6 | 14.6–14.6 | 0.49 | 0.12 | 0.024 |
| M8c, one allocate per budget | FOUNDERS | cuda | 0.1 | allocate(30 s) | 1 | 29.7 | 29.7–29.7 | 0.99 | 0.25 | 0.050 |
| M8c, one allocate per budget | FOUNDERS | cuda | 0.1 | allocate(120 s) | 1 | 29.1 | 29.1–29.1 | 0.97 | 0.24 | 0.049 |
| M8c, one allocate per budget | FOUNDERS | cuda | 0.1 | allocate(600 s) | 1 | 29.2 | 29.2–29.2 | 0.97 | 0.24 | 0.049 |
| M8c, one allocate per budget | FOUNDERS_B1 | cpu | 1.0 | allocate(30 s) | 1 | 87.9 | 87.9–87.9 | 2.93 | 0.73 | 0.146 |
| M8c, one allocate per budget | FOUNDERS_B1 | cpu | 1.0 | allocate(120 s) | 1 | 87.7 | 87.7–87.7 | 2.92 | 0.73 | 0.146 |
| M8c, one allocate per budget | FOUNDERS_B1 | cpu | 1.0 | allocate(600 s) | 1 | 88.9 | 88.9–88.9 | 2.96 | 0.74 | 0.148 |
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | allocate(7.5 s) | 1 | 4.2 | 4.2–4.2 | 0.14 | 0.04 | 0.007 |
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | allocate(30 s) | 1 | 4.1 | 4.1–4.1 | 0.14 | 0.03 | 0.007 |
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | allocate(120 s) | 1 | 5.5 | 5.5–5.5 | 0.18 | 0.05 | 0.009 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | allocate(7.5 s) | 1 | 4.5 | 4.5–4.5 | 0.15 | 0.04 | 0.007 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | allocate(30 s) | 1 | 4.6 | 4.6–4.6 | 0.15 | 0.04 | 0.008 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | allocate(120 s) | 1 | 4.3 | 4.3–4.3 | 0.14 | 0.04 | 0.007 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | allocate(7.5 s) | 1 | 14.6 | 14.6–14.6 | 0.49 | 0.12 | 0.024 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | allocate(30 s) | 1 | 15.1 | 15.1–15.1 | 0.50 | 0.13 | 0.025 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | allocate(120 s) | 1 | 14.3 | 14.3–14.3 | 0.48 | 0.12 | 0.024 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | allocate(7.5 s) | 1 | 3.1 | 3.1–3.1 | 0.10 | 0.03 | 0.005 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | allocate(30 s) | 1 | 3.0 | 3.0–3.0 | 0.10 | 0.03 | 0.005 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | allocate(120 s) | 1 | 4.1 | 4.1–4.1 | 0.14 | 0.03 | 0.007 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | allocate(7.5 s) | 1 | 2.9 | 2.9–2.9 | 0.10 | 0.02 | 0.005 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | allocate(30 s) | 1 | 2.9 | 2.9–2.9 | 0.10 | 0.02 | 0.005 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | allocate(120 s) | 1 | 4.8 | 4.8–4.8 | 0.16 | 0.04 | 0.008 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | allocate(7.5 s) | 1 | 8.4 | 8.4–8.4 | 0.28 | 0.07 | 0.014 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | allocate(30 s) | 1 | 8.8 | 8.8–8.8 | 0.29 | 0.07 | 0.015 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | allocate(120 s) | 1 | 14.9 | 14.9–14.9 | 0.50 | 0.12 | 0.025 |

Plans run (G4 accuracy): estimate of the scans that ran vs their seconds

| code | arm | device | bench_seconds | budget (s) | planning (s) | est (s) | actual (s) | actual / est |
|---|---|---|---|---|---|---|---|---|
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | 7.5 | 4.2 | 0.49 | 0.49 | 0.98 |
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | 30 | 4.1 | 18.24 | 17.49 | 0.96 |
| M8c G4, bench 0.1, plan run | EUR_F | cpu | 0.1 | 120 | 5.5 | 106.92 | 103.91 | 0.97 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | 7.5 | 4.5 | 3.66 | 3.54 | 0.97 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | 30 | 4.6 | 28.85 | 27.37 | 0.95 |
| M8c G4, bench 0.1, plan run | AFR_F | cpu | 0.1 | 120 | 4.3 | 83.51 | 80.68 | 0.97 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | 7.5 | 14.6 | 7.19 | 6.89 | 0.96 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | 30 | 15.1 | 13.64 | 14.36 | 1.05 |
| M8c G4, bench 0.1, plan run | FOUNDERS | cpu | 0.1 | 120 | 14.3 | 113.88 | 105.06 | 0.92 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | 7.5 | 3.1 | 0.49 | 0.49 | 0.98 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | 30 | 3.0 | 29.65 | 28.99 | 0.98 |
| M8c G4, bench auto, plan run | EUR_F | cpu | auto | 120 | 4.1 | 97.48 | 102.32 | 1.05 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | 7.5 | 2.9 | 3.72 | 3.70 | 0.99 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | 30 | 2.9 | 27.32 | 27.51 | 1.01 |
| M8c G4, bench auto, plan run | AFR_F | cpu | auto | 120 | 4.8 | 119.34 | 120.41 | 1.01 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | 7.5 | 8.4 | 7.01 | 6.10 | 0.87 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | 30 | 8.8 | 18.62 | 20.84 | 1.12 |
| M8c G4, bench auto, plan run | FOUNDERS | cpu | auto | 120 | 14.9 | 112.64 | 104.97 | 0.93 |

Per-phase exclusive seconds (median over repeats):

- M8 reference EUR_F cpu ladder (bench 0.1): setup.other 1.30, window_ladder:scan_annot 0.94, power_sample 0.73, allocate:scan_annot 0.31
- M8 reference EUR_F cuda ladder (bench 0.1): window_ladder:scan_annot 2.22, setup.other 1.09, power_sample 0.70, allocate:scan_annot 0.07
- M8 reference AFR_F cpu ladder (bench 0.1): window_ladder:scan_annot 1.13, setup.other 1.06, allocate:scan_annot 0.72, power_sample 0.61
- M8 reference AFR_F cuda ladder (bench 0.1): window_ladder:scan_annot 2.61, setup.other 1.05, allocate:scan_annot 0.77, power_sample 0.58
- M8 reference FOUNDERS cpu ladder (bench 0.1): window_ladder:scan_annot 10.04, allocate:scan_annot 2.41, setup.other 1.05, power_sample 0.81, allocate 0.07
- M8 reference FOUNDERS cuda ladder (bench 0.1): window_ladder:scan_annot 33.95, allocate:scan_annot 6.69, setup.other 1.01, power_sample 0.77, allocate 0.07
- M8 reference FOUNDERS_B1 cpu ladder (bench 1.0): window_ladder:scan_annot 49.38, allocate:scan_annot 20.90, setup.other 1.11, power_sample 0.89, allocate 0.08
- M8b reference EUR_F cpu ladder (bench 0.1): long 1.74, long:scan_engine 1.41, window_ladder:scan_annot 1.39, setup.other 1.24, power_sample 0.60, key_affine:scan_annot 0.35, long:scan_annot 0.26, prefix_count 0.15
- M8b reference EUR_F cuda ladder (bench 0.1): window_ladder:scan_annot 2.21, setup.other 1.13, power_sample 0.64, key_affine:scan_annot 0.07
- M8b reference AFR_F cpu ladder (bench 0.1): long 1.66, setup.other 1.19, long:scan_engine 1.18, window_ladder:scan_annot 1.13, large_key:scan_engine 1.03, key_affine:scan_annot 0.73, power_sample 0.66, long:scan_annot 0.27, prefix_count 0.16
- M8b reference AFR_F cuda ladder (bench 0.1): window_ladder:scan_annot 2.79, setup.other 1.56, key_affine:scan_annot 1.09, power_sample 0.88
- M8b reference FOUNDERS cpu ladder (bench 0.1): long 16.66, window_ladder:scan_annot 10.44, long:scan_engine 6.02, long:scan_annot 3.45, large_key:scan_engine 2.94, key_affine:scan_annot 1.66, prefix_count 1.51, setup.other 1.11, power_sample 0.81, setup.ld_within 0.06
- M8b reference FOUNDERS cuda ladder (bench 0.1): window_ladder:scan_annot 38.06, key_affine:scan_annot 6.78, setup.other 1.21, power_sample 1.07, setup.ld_within 0.06
- M8b reference FOUNDERS_B1 cpu ladder (bench 1.0): long:scan_engine 48.52, window_ladder:scan_annot 40.07, key_affine:scan_annot 31.83, large_key:scan_engine 24.15, long 22.61, long:scan_annot 13.04, power_sample 2.31, prefix_count 2.17, setup.other 1.35, setup.ld_within 0.06, allocate 0.05
- M8c final EUR_F cpu ladder (bench 0.1): setup.other 1.28, window_ladder:scan_annot 0.73, window_ladder:scan_engine 0.62, long:scan_engine 0.59, power_sample 0.42, long:scan_annot 0.26, long 0.18, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16
- M8c final EUR_F cuda ladder (bench 0.1): window_ladder:scan_annot 1.09, setup.other 1.08, window_ladder:scan_engine 1.05, power_sample 0.40
- M8c final AFR_F cpu ladder (bench 0.1): setup.other 1.04, window_ladder:scan_annot 0.61, long:scan_engine 0.61, window_ladder:scan_engine 0.47, power_sample 0.41, key_affine:scan_annot 0.36, key_affine:scan_engine 0.35, long:scan_annot 0.27, long 0.15
- M8c final AFR_F cuda ladder (bench 0.1): window_ladder:scan_annot 1.28, window_ladder:scan_engine 1.22, setup.other 1.04, power_sample 0.41, key_affine:scan_annot 0.39, key_affine:scan_engine 0.38
- M8c final FOUNDERS cpu ladder (bench 0.1): long:scan_engine 2.19, window_ladder:scan_annot 2.12, long:scan_annot 1.97, window_ladder:scan_engine 1.58, long 1.52, key_affine:scan_annot 1.21, key_affine:scan_engine 1.08, setup.other 1.03, prefix_count 0.67, power_sample 0.63, large_key:scan_engine 0.18, setup.ld_within 0.06
- M8c final FOUNDERS cuda ladder (bench 0.1): window_ladder:scan_annot 11.53, window_ladder:scan_engine 9.27, key_affine:scan_annot 3.33, key_affine:scan_engine 3.25, setup.other 1.00, power_sample 0.62, setup.ld_within 0.06
- M8c final FOUNDERS_B1 cpu ladder (bench 1.0): window_ladder:scan_annot 19.70, window_ladder:scan_engine 18.02, long:scan_engine 16.23, key_affine:scan_annot 10.64, key_affine:scan_engine 10.35, long:scan_annot 8.16, long 1.56, setup.other 1.00, prefix_count 0.70, power_sample 0.65, setup.ld_within 0.06
- M8c, one allocate per budget EUR_F cpu 30.0 (bench 0.1): setup.other 1.47, window_ladder:scan_annot 0.74, window_ladder:scan_engine 0.61, long:scan_engine 0.57, power_sample 0.40, long:scan_annot 0.26, long 0.16, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16
- M8c, one allocate per budget EUR_F cpu 120.0 (bench 0.1): setup.other 1.27, window_ladder:scan_annot 0.72, window_ladder:scan_engine 0.61, long:scan_engine 0.58, power_sample 0.40, long:scan_annot 0.25, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16, long 0.15
- M8c, one allocate per budget EUR_F cpu 600.0 (bench 0.1): setup.other 1.13, window_ladder:scan_annot 0.71, window_ladder:scan_engine 0.61, long:scan_engine 0.58, power_sample 0.41, long:scan_annot 0.26, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16, long 0.15
- M8c, one allocate per budget EUR_F cuda 30.0 (bench 0.1): window_ladder:scan_annot 1.09, setup.other 1.09, window_ladder:scan_engine 1.06, power_sample 0.42, gpu_warm 0.34
- M8c, one allocate per budget EUR_F cuda 120.0 (bench 0.1): window_ladder:scan_annot 1.09, setup.other 1.05, window_ladder:scan_engine 1.05, power_sample 0.39
- M8c, one allocate per budget EUR_F cuda 600.0 (bench 0.1): setup.other 1.11, window_ladder:scan_annot 1.09, window_ladder:scan_engine 1.06, power_sample 0.40
- M8c, one allocate per budget AFR_F cpu 30.0 (bench 0.1): setup.other 1.12, long:scan_engine 0.68, window_ladder:scan_annot 0.62, window_ladder:scan_engine 0.46, power_sample 0.39, key_affine:scan_annot 0.35, key_affine:scan_engine 0.34, long:scan_annot 0.29, long 0.16
- M8c, one allocate per budget AFR_F cpu 120.0 (bench 0.1): setup.other 1.06, long:scan_engine 0.55, window_ladder:scan_annot 0.44, power_sample 0.40, key_affine:scan_annot 0.36, key_affine:scan_engine 0.35, window_ladder:scan_engine 0.32, long:scan_annot 0.24, long 0.15
- M8c, one allocate per budget AFR_F cpu 600.0 (bench 0.1): setup.other 1.06, long:scan_engine 0.68, window_ladder:scan_annot 0.44, power_sample 0.38, key_affine:scan_annot 0.34, key_affine:scan_engine 0.33, window_ladder:scan_engine 0.31, long:scan_annot 0.29, long 0.16
- M8c, one allocate per budget AFR_F cuda 30.0 (bench 0.1): window_ladder:scan_annot 1.31, window_ladder:scan_engine 1.25, setup.other 1.08, key_affine:scan_engine 0.52, key_affine:scan_annot 0.43, power_sample 0.39, gpu_warm 0.34
- M8c, one allocate per budget AFR_F cuda 120.0 (bench 0.1): window_ladder:scan_annot 1.29, window_ladder:scan_engine 1.26, setup.other 1.05, key_affine:scan_annot 0.39, key_affine:scan_engine 0.39, power_sample 0.38
- M8c, one allocate per budget AFR_F cuda 600.0 (bench 0.1): window_ladder:scan_annot 1.29, window_ladder:scan_engine 1.23, setup.other 1.07, power_sample 0.42, key_affine:scan_annot 0.39, key_affine:scan_engine 0.38
- M8c, one allocate per budget FOUNDERS cpu 30.0 (bench 0.1): window_ladder:scan_annot 2.23, long:scan_engine 2.13, long:scan_annot 1.93, window_ladder:scan_engine 1.70, long 1.58, key_affine:scan_annot 1.33, key_affine:scan_engine 1.21, setup.other 1.08, prefix_count 0.71, power_sample 0.61, large_key:scan_engine 0.18, setup.ld_within 0.06
- M8c, one allocate per budget FOUNDERS cpu 120.0 (bench 0.1): window_ladder:scan_annot 2.41, long:scan_engine 2.23, long:scan_annot 2.17, window_ladder:scan_engine 1.73, long 1.56, setup.other 1.10, key_affine:scan_annot 0.78, power_sample 0.72, prefix_count 0.71, key_affine:scan_engine 0.65, large_key:scan_engine 0.35, setup.ld_within 0.06
- M8c, one allocate per budget FOUNDERS cpu 600.0 (bench 0.1): window_ladder:scan_annot 2.20, long:scan_engine 2.17, long:scan_annot 2.03, window_ladder:scan_engine 1.56, long 1.52, key_affine:scan_annot 1.23, key_affine:scan_engine 1.11, setup.other 1.09, prefix_count 0.69, power_sample 0.68, large_key:scan_engine 0.18, setup.ld_within 0.06
- M8c, one allocate per budget FOUNDERS cuda 30.0 (bench 0.1): window_ladder:scan_annot 11.56, window_ladder:scan_engine 9.32, key_affine:scan_annot 3.37, key_affine:scan_engine 3.27, setup.other 1.06, power_sample 0.62, gpu_warm 0.34, setup.ld_within 0.05
- M8c, one allocate per budget FOUNDERS cuda 120.0 (bench 0.1): window_ladder:scan_annot 11.54, window_ladder:scan_engine 9.24, key_affine:scan_annot 3.32, key_affine:scan_engine 3.26, setup.other 1.01, power_sample 0.60, setup.ld_within 0.05
- M8c, one allocate per budget FOUNDERS cuda 600.0 (bench 0.1): window_ladder:scan_annot 11.53, window_ladder:scan_engine 9.26, key_affine:scan_annot 3.32, key_affine:scan_engine 3.23, setup.other 1.05, power_sample 0.64, setup.ld_within 0.06
- M8c, one allocate per budget FOUNDERS_B1 cpu 30.0 (bench 1.0): window_ladder:scan_annot 19.85, window_ladder:scan_engine 18.39, long:scan_engine 16.57, key_affine:scan_annot 10.53, key_affine:scan_engine 10.43, long:scan_annot 8.16, long 1.51, setup.other 1.01, prefix_count 0.68, power_sample 0.61, setup.ld_within 0.05
- M8c, one allocate per budget FOUNDERS_B1 cpu 120.0 (bench 1.0): window_ladder:scan_annot 19.58, window_ladder:scan_engine 18.17, long:scan_engine 16.94, key_affine:scan_annot 10.45, key_affine:scan_engine 10.19, long:scan_annot 8.30, long 1.56, setup.other 1.03, prefix_count 0.69, power_sample 0.62, setup.ld_within 0.05
- M8c, one allocate per budget FOUNDERS_B1 cpu 600.0 (bench 1.0): window_ladder:scan_annot 20.13, window_ladder:scan_engine 18.33, long:scan_engine 16.78, key_affine:scan_engine 10.75, key_affine:scan_annot 10.61, long:scan_annot 8.24, long 1.55, setup.other 1.05, prefix_count 0.72, power_sample 0.62, setup.ld_within 0.05
- M8c G4, bench 0.1, plan run EUR_F cpu 7.5 (bench 0.1): setup.other 1.46, long:scan_engine 0.54, window_ladder:scan_annot 0.50, power_sample 0.48, window_ladder:scan_engine 0.36, long:scan_annot 0.24, long 0.17, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16
- M8c G4, bench 0.1, plan run EUR_F cpu 30.0 (bench 0.1): setup.other 1.36, long:scan_engine 0.55, power_sample 0.52, window_ladder:scan_annot 0.50, window_ladder:scan_engine 0.37, long:scan_annot 0.24, long 0.16, key_affine:scan_annot 0.16, key_affine:scan_engine 0.16
- M8c G4, bench 0.1, plan run EUR_F cpu 120.0 (bench 0.1): setup.other 1.31, window_ladder:scan_annot 1.14, window_ladder:scan_engine 0.94, power_sample 0.64, long:scan_engine 0.61, long:scan_annot 0.27, key_affine:scan_engine 0.18, long 0.17, key_affine:scan_annot 0.17
- M8c G4, bench 0.1, plan run AFR_F cpu 7.5 (bench 0.1): setup.other 1.25, long:scan_engine 0.56, power_sample 0.51, window_ladder:scan_annot 0.51, key_affine:scan_annot 0.38, key_affine:scan_engine 0.37, window_ladder:scan_engine 0.34, long:scan_annot 0.25, long 0.17
- M8c G4, bench 0.1, plan run AFR_F cpu 30.0 (bench 0.1): setup.other 1.27, long:scan_engine 0.54, power_sample 0.52, window_ladder:scan_annot 0.51, key_affine:scan_annot 0.42, key_affine:scan_engine 0.41, window_ladder:scan_engine 0.35, long:scan_annot 0.24, long 0.17
- M8c G4, bench 0.1, plan run AFR_F cpu 120.0 (bench 0.1): setup.other 1.19, long:scan_engine 0.56, window_ladder:scan_annot 0.51, power_sample 0.46, key_affine:scan_annot 0.36, key_affine:scan_engine 0.36, window_ladder:scan_engine 0.34, long:scan_annot 0.24, long 0.19
- M8c G4, bench 0.1, plan run FOUNDERS cpu 7.5 (bench 0.1): long:scan_engine 2.30, long:scan_annot 2.25, window_ladder:scan_annot 2.08, long 1.69, window_ladder:scan_engine 1.42, setup.other 1.24, key_affine:scan_annot 0.84, prefix_count 0.76, power_sample 0.72, key_affine:scan_engine 0.71, large_key:scan_engine 0.38, setup.ld_within 0.06
- M8c G4, bench 0.1, plan run FOUNDERS cpu 30.0 (bench 0.1): window_ladder:scan_annot 2.55, long:scan_annot 2.14, long:scan_engine 1.93, window_ladder:scan_engine 1.86, long 1.65, setup.other 1.17, key_affine:scan_annot 0.89, key_affine:scan_engine 0.76, prefix_count 0.76, power_sample 0.73, large_key:scan_engine 0.51, setup.ld_within 0.07
- M8c G4, bench 0.1, plan run FOUNDERS cpu 120.0 (bench 0.1): long:scan_engine 2.26, long:scan_annot 2.21, window_ladder:scan_annot 2.10, long 1.68, window_ladder:scan_engine 1.40, setup.other 1.20, key_affine:scan_annot 0.76, prefix_count 0.76, power_sample 0.74, key_affine:scan_engine 0.64, large_key:scan_engine 0.38, setup.ld_within 0.06
- M8c G4, bench auto, plan run EUR_F cpu 7.5 (bench auto): setup.other 1.47, power_sample 0.50, window_ladder:scan_annot 0.25, long:scan_engine 0.23, window_ladder:scan_engine 0.17, long 0.16, long:scan_annot 0.12, key_affine:scan_annot 0.05, key_affine:scan_engine 0.05
- M8c G4, bench auto, plan run EUR_F cpu 30.0 (bench auto): setup.other 1.37, power_sample 0.50, window_ladder:scan_annot 0.23, long:scan_engine 0.22, window_ladder:scan_engine 0.18, long 0.16, long:scan_annot 0.11, key_affine:scan_annot 0.05, key_affine:scan_engine 0.05
- M8c G4, bench auto, plan run EUR_F cpu 120.0 (bench auto): setup.other 1.29, long:scan_engine 0.58, power_sample 0.51, window_ladder:scan_annot 0.49, window_ladder:scan_engine 0.36, long:scan_annot 0.26, long 0.17, key_affine:scan_annot 0.16, key_affine:scan_engine 0.15
- M8c G4, bench auto, plan run AFR_F cpu 7.5 (bench auto): setup.other 1.22, power_sample 0.49, window_ladder:scan_annot 0.24, long:scan_engine 0.21, window_ladder:scan_engine 0.17, long 0.17, key_affine:scan_annot 0.11, long:scan_annot 0.11, key_affine:scan_engine 0.11
- M8c G4, bench auto, plan run AFR_F cpu 30.0 (bench auto): setup.other 1.15, power_sample 0.50, window_ladder:scan_annot 0.24, long:scan_engine 0.21, long 0.17, window_ladder:scan_engine 0.17, long:scan_annot 0.11, key_affine:scan_annot 0.11, key_affine:scan_engine 0.10
- M8c G4, bench auto, plan run AFR_F cpu 120.0 (bench auto): setup.other 1.16, long:scan_engine 0.74, window_ladder:scan_annot 0.59, window_ladder:scan_engine 0.44, power_sample 0.40, key_affine:scan_annot 0.40, key_affine:scan_engine 0.38, long:scan_annot 0.35, long 0.17
- M8c G4, bench auto, plan run FOUNDERS cpu 7.5 (bench auto): long 1.63, long:scan_annot 1.33, setup.other 1.25, window_ladder:scan_annot 0.82, long:scan_engine 0.80, power_sample 0.78, prefix_count 0.76, window_ladder:scan_engine 0.39, key_affine:scan_annot 0.21, key_affine:scan_engine 0.16, large_key:scan_engine 0.11, setup.ld_within 0.07
- M8c G4, bench auto, plan run FOUNDERS cpu 30.0 (bench auto): long 1.74, long:scan_annot 1.33, setup.other 1.30, power_sample 0.85, prefix_count 0.83, long:scan_engine 0.82, window_ladder:scan_annot 0.82, window_ladder:scan_engine 0.40, key_affine:scan_annot 0.21, key_affine:scan_engine 0.17, large_key:scan_engine 0.12, setup.ld_within 0.06
- M8c G4, bench auto, plan run FOUNDERS cpu 120.0 (bench auto): long:scan_engine 2.18, long:scan_annot 2.17, window_ladder:scan_annot 2.08, long 1.78, window_ladder:scan_engine 1.40, setup.other 1.26, key_affine:scan_annot 0.90, power_sample 0.83, prefix_count 0.82, key_affine:scan_engine 0.77, large_key:scan_engine 0.50, setup.ld_within 0.06
