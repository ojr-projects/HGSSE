# GPU scan benchmark results (M2/M3)

Produced by `python bench/bench_gpu.py --reps 2 --cpu-seconds 3` (full mode) and a kernel
organisation sweep (`variant=` option of `scan_cuda`). Synthetic, uncorrelated binary data
(`make_bits`: per-locus frequency U(0.1, 0.5)); no external data.

## Hardware and settings

- GPU: NVIDIA GeForce RTX 4070 12 GB (sm_89, 46 SMs), driver 610.88, CUDA 12.9, under WSL2
  (desktop uses about 1.9 GB of the GPU). Nsight Compute cannot read counters under this WSL2
  setup (`ERR_NVGPUCTRPERM`), so there are no profiler numbers; all figures are wall-clock or
  CUDA-event timings.
- CPU: AMD Ryzen 9 7900X, 24 hardware threads, OpenMP `scan_cpu` (M1 engine), same topology,
  same metric, same `top_k`; L calibrated so the CPU run takes about 3 s (rates are per second,
  so the different L does not bias the comparison).
- GPU settings: defaults (`block_threads=256`, `capacity=2^20`, `margin=1e-3`,
  `target_launch_seconds=0.15`, default kernel organisation), `top_k=100`. L = 1e9 / M,
  window topologies W = 92 / 31 / 20 for k = 3 / 4 / 5, giving 1.0e9 to 4.7e9 candidates
  per GPU run. Best of 2 runs after a 3 s warm-up (the GPU clocks ramp up from idle; without
  warm-up the first scan is noticeably slower).
- "end-to-end" = whole `scan_cuda` call (upload, all launches, host rescoring, TopK);
  "kernel" = sum of kernel times. sample-tuples/s = evals/s x M.

## GPU vs CPU (24 threads)

| k | W | M | metric | GPU candidates | GPU s (end-to-end) | GPU evals/s | GPU kernel evals/s | GPU sample-tuples/s | CPU evals/s | CPU sample-tuples/s | GPU/CPU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 92 | 1024 | g2 topK | 4.09e+09 | 0.51 | 8.08e+09 | 9.46e+09 | 8.28e+12 | 1.96e+08 | 2e+11 | 41.3x |
| 3 | 92 | 1024 | g2 hist | 4.09e+09 | 0.99 | 4.12e+09 | 4.43e+09 | 4.22e+12 | 8.14e+07 | 8.33e+10 | 50.6x |
| 3 | 92 | 1024 | coinfo | 4.09e+09 | 1.81 | 2.26e+09 | 2.35e+09 | 2.31e+12 | 1.29e+08 | 1.32e+11 | 17.5x |
| 3 | 92 | 1024 | parity | 4.09e+09 | 0.35 | 1.15e+10 | 1.43e+10 | 1.18e+13 | 7.92e+08 | 8.11e+11 | 14.5x |
| 3 | 92 | 4096 | g2 topK | 1.02e+09 | 0.40 | 2.53e+09 | 3.06e+09 | 1.04e+13 | 1.6e+08 | 6.56e+11 | 15.8x |
| 3 | 92 | 4096 | g2 hist | 1.02e+09 | 0.49 | 2.08e+09 | 2.46e+09 | 8.5e+12 | 7.53e+07 | 3.08e+11 | 27.6x |
| 3 | 92 | 4096 | coinfo | 1.02e+09 | 0.54 | 1.91e+09 | 2.18e+09 | 7.81e+12 | 1.08e+08 | 4.42e+11 | 17.7x |
| 3 | 92 | 4096 | parity | 1.02e+09 | 0.20 | 5.06e+09 | 7.59e+09 | 2.07e+13 | 6.22e+08 | 2.55e+12 | 8.1x |
| 4 | 31 | 1024 | g2 topK | 4.39e+09 | 1.19 | 3.7e+09 | 3.92e+09 | 3.78e+12 | 1.45e+08 | 1.49e+11 | 25.4x |
| 4 | 31 | 1024 | g2 hist | 4.39e+09 | 4.22 | 1.04e+09 | 1.06e+09 | 1.06e+12 | 5.96e+07 | 6.11e+10 | 17.4x |
| 4 | 31 | 1024 | coinfo | 4.39e+09 | 4.49 | 9.78e+08 | 9.93e+08 | 1e+12 | 6.2e+07 | 6.35e+10 | 15.8x |
| 4 | 31 | 1024 | parity | 4.39e+09 | 0.41 | 1.08e+10 | 1.3e+10 | 1.1e+13 | 7.65e+08 | 7.84e+11 | 14.1x |
| 4 | 31 | 4096 | g2 topK | 1.1e+09 | 0.93 | 1.18e+09 | 1.27e+09 | 4.83e+12 | 1.24e+08 | 5.08e+11 | 9.5x |
| 4 | 31 | 4096 | g2 hist | 1.1e+09 | 1.29 | 8.49e+08 | 8.98e+08 | 3.48e+12 | 5.48e+07 | 2.24e+11 | 15.5x |
| 4 | 31 | 4096 | coinfo | 1.1e+09 | 1.44 | 7.59e+08 | 7.98e+08 | 3.11e+12 | 5.29e+07 | 2.16e+11 | 14.4x |
| 4 | 31 | 4096 | parity | 1.1e+09 | 0.27 | 4.08e+09 | 5.56e+09 | 1.67e+13 | 5.86e+08 | 2.4e+12 | 7.0x |
| 5 | 20 | 1024 | g2 topK | 4.73e+09 | 4.49 | 1.05e+09 | 1.07e+09 | 1.08e+12 | 7.36e+07 | 7.53e+10 | 14.3x |
| 5 | 20 | 1024 | g2 hist | 4.73e+09 | 24.01 | 1.97e+08 | 1.98e+08 | 2.02e+11 | 3.96e+07 | 4.06e+10 | 5.0x |
| 5 | 20 | 1024 | coinfo | 4.73e+09 | 14.27 | 3.32e+08 | 3.34e+08 | 3.4e+11 | 2.31e+07 | 2.36e+10 | 14.4x |
| 5 | 20 | 1024 | parity | 4.73e+09 | 0.52 | 9.02e+09 | 1.05e+10 | 9.24e+12 | 5.97e+08 | 6.11e+11 | 15.1x |
| 5 | 20 | 4096 | g2 topK | 1.18e+09 | 3.37 | 3.51e+08 | 3.6e+08 | 1.44e+12 | 5.79e+07 | 2.37e+11 | 6.1x |
| 5 | 20 | 4096 | g2 hist | 1.18e+09 | 5.81 | 2.04e+08 | 2.07e+08 | 8.34e+11 | 3.05e+07 | 1.25e+11 | 6.7x |
| 5 | 20 | 4096 | coinfo | 1.18e+09 | 5.84 | 2.02e+08 | 2.05e+08 | 8.29e+11 | 1.97e+07 | 8.08e+10 | 10.3x |
| 5 | 20 | 4096 | parity | 1.18e+09 | 0.41 | 2.87e+09 | 3.53e+09 | 1.18e+13 | 4.46e+08 | 1.82e+12 | 6.4x |

Rows: `g2 topK` = G2 with top_k=100 and no histogram (the threshold-screened path);
`g2 hist` = G2 with histogram (every candidate gets a float z, so the screen cannot skip the
refined bound); `coinfo` and `parity` = top_k=100 with histogram off.

## M3 gate (2+2 split, unbounded gap)

`binary_ld` M=1024, L=10000, split topology 2+2 with inner window 15 and unbounded outer gap,
planted XOR at (1000, 1007, 7007, 7019) (outer gap 6000):
11,212,909,800 candidates, **3.05 s wall** (kernel 3.00 s, 3.68e9 evals/s), rank 1 =
(1000, 1007, 7007, 7019), score 72.43 (next best ~40.5), 16,648 screen survivors recounted on
the host, 28 launches. The pytest gate (`tests/test_scan_gpu.py::test_m3_gate_2plus2_recovery`,
marked `slow` and `gpu`) measured 2.97 s; limit is 120 s.

## Kernel organisations measured (G2, top_k=100, kernel evals/s, after warm-up)

The kernel enumerates, per thread, one last-block anchor and a group of R last-site options
that share the first k-1 columns; the 2^(k-1) AND-monomials of the shared prefix are built
once per 32-bit word and reused by all R options (each option costs 2^(k-1) POPCs per word).
R trades reuse against registers (k=4/R=8 uses ~174 registers, k=5/R=4 ~250, k=6 spills).

| k | W | M | R=1 | R=2 | R=4 (default) | R=8 | R=16 |
|---|---|---|---|---|---|---|---|
| 3 | 92 | 1024 | 5.99e9 | 7.88e9 | **9.52e9** | 8.67e9 | 5.06e9 |
| 4 | 31 | 1024 | 2.66e9 | 3.38e9 | **3.88e9** | 2.10e9 | n/a |
| 4 | 31 | 4096 | 7.57e8 | 1.03e9 | **1.24e9** | 8.39e8 | n/a |
| 5 | 20 | 1024 | 5.33e8 | 9.12e8 | **1.06e9** | n/a | n/a |

A third organisation, splitting the 2^(k-1) monomial accumulators across threads (H-split),
was implemented and measured equal to R=4 at k=4/5 (within noise), so it was removed to keep
the code small. Default: R=4 for k=3..6 with g2/coinfo, R=8 for k=2 and for parity.

## Interpretation (honest notes)

- Counting bound: sm_89 issues 16 POPC/clk/SM; at ~2.5 GHz on 46 SMs that is about
  1.8e12 POPC/s. A candidate costs 2^(k-1) x M/32 POPCs, giving bounds of about 1.4e10
  (k=3), 7.2e9 (k=4) and 3.6e9 (k=5) evals/s at M=1024. Measured G2 top-K kernel rates are
  about 66 %, 54 % and 30 % of that. k=5/6 lose to register pressure (fewer resident warps),
  k=6 additionally spills.
- Count-only (top_k=0) runs reach 4.4e9 (k=4) and 1.4e9 (k=5) evals/s, so G2 scoring plus
  screen costs ~20 % at k=4.
- `g2 hist` at k>=4 is much slower than `g2 topK` because every candidate needs the refined
  (bracketed Newton) float bound for its z value; at k=5 that dominates (2e8 evals/s).
- coinfo is computed in double precision on the device so the result is bit-identical to the
  CPU and can be compared exactly against the threshold. The RTX 4070 has 1/64-rate FP64, so
  coinfo is FP64-bound (~1e9 evals/s at k=4). A float pre-screen with a proven error bound
  would fix this but was not implemented.
- Going from M=1024 to M=4096 (4x the work per candidate), g2 drops about 3x and parity
  only about 2x: at M=1024 the per-candidate fixed costs (scoring, screen, enumeration)
  are a large share of the time, and parity at M=1024 is not POPC-bound. The M=4096 scans
  are short (0.2-1 s), so launch and threshold-settling overhead shows in end-to-end numbers.
- End-to-end vs kernel: the difference is upload, host rescoring of survivors and the
  ramp-up of the batch size while the top-K threshold settles; 5-20 % on these scans,
  more on scans under ~0.3 s.
- The CPU side is the M1 OpenMP engine with 24 threads; GPU/CPU ratios are 6x-50x.
