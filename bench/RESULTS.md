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

## M6b: sample strata on the GPU (`bench/bench_strata_gpu.py --seconds 2`)

RTX 4070 vs CPU engine with 24 threads. Window topologies as above (k=3 W=92, k=4 W=31),
independent sites (MAF 0.1-0.5), samples assigned to S strata uniformly at random (all
counted). top_k=100. "hist" = histogram mode (signed common z of every candidate). Rates are
end-to-end evaluations/s; each device's L is calibrated so one run takes about 2 s. Last
column: fraction of candidates the GPU screen passes to host rescoring.

| k | M | S | mode | GPU evals/s | CPU evals/s | GPU/CPU | GPU survivors / evaluated |
|---|---|---|---|---|---|---|---|
| 3 | 1024 | - | topK (unstratified) | 6.05e+09 | 1.91e+08 | 31.7x | 7.7e-06 |
| 3 | 1024 | - | hist (unstratified) | 1.91e+09 | 5.91e+07 | 32.4x | 7.7e-06 |
| 3 | 1024 | 2 | topK common | 3.52e+09 | 7.3e+07 | 48.2x | 9.6e-06 |
| 3 | 1024 | 2 | topK sum | 3.67e+09 | 5.6e+07 | 65.6x | 8e-06 |
| 3 | 1024 | 2 | hist | 5.14e+08 | 7.45e+06 | 69.0x | 2.3e-05 |
| 3 | 1024 | 4 | topK common | 2.34e+09 | 2.86e+07 | 81.6x | 1.7e-05 |
| 3 | 1024 | 4 | topK sum | 2.57e+09 | 3.39e+07 | 75.9x | 7.6e-06 |
| 3 | 1024 | 4 | hist | 2.14e+08 | 3.12e+06 | 68.7x | 8.6e-05 |
| 3 | 1024 | 8 | topK common | 1.33e+09 | 7.4e+06 | 179.3x | 8.7e-05 |
| 3 | 1024 | 8 | topK sum | 1.63e+09 | 1.5e+07 | 108.7x | 8.3e-06 |
| 3 | 1024 | 8 | hist | 6.19e+07 | 1.41e+06 | 43.8x | 0.00055 |
| 3 | 1024 | 32 | topK common | 5.94e+07 | 1.02e+06 | 58.2x | 0.0012 |
| 3 | 1024 | 32 | topK sum | 4.68e+08 | 3.05e+06 | 153.5x | 3.1e-05 |
| 3 | 1024 | 32 | hist | 4.77e+06 | 4.1e+05 | 11.6x | 0.0087 |
| 3 | 4096 | - | topK (unstratified) | 2.15e+09 | 1.25e+08 | 17.3x | 3.1e-05 |
| 3 | 4096 | - | hist (unstratified) | 1.21e+09 | 4.62e+07 | 26.1x | 3.1e-05 |
| 3 | 4096 | 2 | topK common | 1.08e+09 | 5.61e+07 | 19.2x | 3.8e-05 |
| 3 | 4096 | 2 | topK sum | 1e+09 | 4.56e+07 | 22.0x | 3e-05 |
| 3 | 4096 | 2 | hist | 4.25e+08 | 7.27e+06 | 58.4x | 3.7e-05 |
| 3 | 4096 | 4 | topK common | 9.68e+08 | 3.03e+07 | 31.9x | 6.5e-05 |
| 3 | 4096 | 4 | topK sum | 8.53e+08 | 2.94e+07 | 29.0x | 3e-05 |
| 3 | 4096 | 4 | hist | 2.75e+08 | 3.58e+06 | 76.9x | 7.4e-05 |
| 3 | 4096 | 8 | topK common | 6.17e+08 | 7.95e+06 | 77.5x | 0.00016 |
| 3 | 4096 | 8 | topK sum | 7.16e+08 | 1.48e+07 | 48.2x | 3.1e-05 |
| 3 | 4096 | 8 | hist | 1.2e+08 | 1.68e+06 | 71.4x | 0.00036 |
| 3 | 4096 | 32 | topK common | 2.98e+07 | 7.65e+05 | 38.9x | 0.0055 |
| 3 | 4096 | 32 | topK sum | 3.85e+08 | 2.88e+06 | 133.8x | 3.2e-05 |
| 3 | 4096 | 32 | hist | 5.89e+06 | 4.02e+05 | 14.7x | 0.015 |
| 4 | 1024 | - | topK (unstratified) | 3.59e+09 | 1.14e+08 | 31.5x | 7.7e-06 |
| 4 | 1024 | - | hist (unstratified) | 5.46e+08 | 4.31e+07 | 12.7x | 1.8e-05 |
| 4 | 1024 | 2 | topK common | 2.14e+09 | 4.26e+07 | 50.2x | 8.9e-06 |
| 4 | 1024 | 2 | topK sum | 1.96e+09 | 3.94e+07 | 49.8x | 7.6e-06 |
| 4 | 1024 | 2 | hist | 6.32e+07 | 6.07e+06 | 10.4x | 0.00016 |
| 4 | 1024 | 4 | topK common | 1.6e+09 | 1.87e+07 | 85.8x | 1.1e-05 |
| 4 | 1024 | 4 | topK sum | 1.52e+09 | 2.36e+07 | 64.5x | 1.1e-05 |
| 4 | 1024 | 4 | hist | 2.47e+07 | 2.58e+06 | 9.6x | 0.00045 |
| 4 | 1024 | 8 | topK common | 9.91e+08 | 6.55e+06 | 151.3x | 1.8e-05 |
| 4 | 1024 | 8 | topK sum | 9.62e+08 | 1.07e+07 | 89.6x | 1.4e-05 |
| 4 | 1024 | 8 | hist | 1.01e+07 | 2.22e+06 | 4.6x | 0.0011 |
| 4 | 1024 | 32 | topK common | 3.2e+08 | 6.6e+06 | 48.5x | 4.5e-05 |
| 4 | 1024 | 32 | topK sum | 3.98e+08 | 7.8e+06 | 51.1x | 2.5e-05 |
| 4 | 1024 | 32 | hist | 7.54e+06 | 3.64e+06 | 2.1x | 0.0017 |
| 4 | 4096 | - | topK (unstratified) | 1.07e+09 | 1.28e+08 | 8.4x | 3e-05 |
| 4 | 4096 | - | hist (unstratified) | 3.81e+08 | 5.52e+07 | 6.9x | 3e-05 |
| 4 | 4096 | 2 | topK common | 1.04e+09 | 5.81e+07 | 17.9x | 3.7e-05 |
| 4 | 4096 | 2 | topK sum | 9.71e+08 | 5.14e+07 | 18.9x | 3e-05 |
| 4 | 4096 | 2 | hist | 9.49e+07 | 8.47e+06 | 11.2x | 0.00012 |
| 4 | 4096 | 4 | topK common | 9.16e+08 | 2.69e+07 | 34.0x | 5.8e-05 |
| 4 | 4096 | 4 | topK sum | 9.37e+08 | 2.94e+07 | 31.9x | 3e-05 |
| 4 | 4096 | 4 | hist | 4.03e+07 | 4.23e+06 | 9.5x | 0.00039 |
| 4 | 4096 | 8 | topK common | 5.36e+08 | 7.48e+06 | 71.7x | 0.00011 |
| 4 | 4096 | 8 | topK sum | 6.98e+08 | 1.33e+07 | 52.3x | 3e-05 |
| 4 | 4096 | 8 | hist | 1.37e+07 | 1.97e+06 | 6.9x | 0.0016 |
| 4 | 4096 | 32 | topK common | 5.24e+07 | 1.27e+06 | 41.3x | 0.00058 |
| 4 | 4096 | 32 | topK sum | 2.75e+08 | 2.64e+06 | 104.2x | 3.8e-05 |
| 4 | 4096 | 32 | hist | 2.03e+06 | 5.94e+05 | 3.4x | 0.0056 |

Strata off, before vs after this change (bench_gpu setup, k=4, M=1024, W=31, L about 976k,
six interleaved before/after process pairs): g2 top-K end-to-end 3.63e9 vs 3.60e9 evals/s
(ranges 3.57-3.70e9 vs 3.50-3.67e9), kernel-only 3.92-4.06e9 vs 3.93-4.03e9, g2 histogram
5.50e8 vs 5.48e8. Within run-to-run noise; the SASS of all 70 pre-existing kernels is
byte-identical (strata kernels live in their own translation unit).

Honest notes:

- Top-K ratios compare runs of different size: the GPU's L is 10-100x the CPU's, and a
  longer scan settles a higher top-K threshold, which helps both screens. The top-K ratios
  (18x-180x) therefore overstate the gain at equal L somewhat; the histogram rows (every
  candidate solved) are a like-for-like comparison.
- Histogram mode with strata is where the GPU gains least: 10-77x at k=3, 2-11x at k=4, and
  only 2.1x (k=4, M=1024, S=32) to 3.4x (M=4096). Each candidate needs a per-stratum float
  root solve for theta-hat (nested Newton), and the per-stratum tables live in local memory
  (5-21 KB of stack per thread at k=4..6, 255 registers at k=6). The CPU's histogram cost
  grows much less with S at k=4 because its solve dominates either way.
- Top-K "common" uses a two-stage certified screen. With only the stage-1 bound
  (per-stratum cheap bound, max of the two sign-separated sums) S=32 passed ~50 % of all
  candidates to the host and ran at 0.6x the CPU (k=3, M=1024: 5.2e5 vs 9.1e5 evals/s).
  Stage 2 (refined per-stratum bounds plus the concavity bound with certified slope
  intervals) brings survivors to 1e-3 and the rate to 5.9e7 (58x).
- Survivors still rise with S (0.1-1.5 % for "common" and histogram at S=32), because the
  certified bounds are looser than the exact solve; that, not counting, limits S=32.

## M7.9: `device="auto"` crossover (`bench/bench_auto_device.py`)

RTX 4070 (WSL2) vs 24 CPU threads, window scans on random binary data, best of 3, warm GPU
(the first CUDA call of a process costs about 0.27-0.29 s of context set-up on top). Ratio =
CPU seconds / GPU seconds; > 1 means the GPU is faster. Selected rows:

| mode | k | M | C (candidates) | CPU s | GPU s | ratio |
|---|---|---|---|---|---|---|
| top-K | 2 | 256 | 3.98e6 | 0.0133 | 0.0156 | 0.85 |
| top-K | 2 | 1024 | 3.98e6 | 0.0159 | 0.0149 | 1.06 |
| top-K | 2 | 4096 | 3.98e6 | 0.0153 | 0.0203 | 0.76 |
| top-K | 2 | 4096 | 1.60e7 | 0.0503 | 0.0401 | 1.25 |
| top-K | 3 | 256 | 2.17e6 | 0.0120 | 0.0166 | 0.72 |
| top-K | 3 | 1024 | 2.17e6 | 0.0158 | 0.0174 | 0.91 |
| top-K | 3 | 4096 | 2.17e6 | 0.0162 | 0.0198 | 0.81 |
| top-K | 3 | 1024 | 8.69e6 | 0.0362 | 0.0172 | 2.10 |
| top-K | 4 | 256 | 2.27e6 | 0.0197 | 0.0176 | 1.12 |
| top-K | 4 | 4096 | 2.27e6 | 0.0250 | 0.0276 | 0.91 |
| top-K | 4 | 4096 | 9.09e6 | 0.0802 | 0.0574 | 1.40 |
| top-K | 5 | 1024 | 1.05e6 | 0.0199 | 0.0191 | 1.04 |
| top-K | 5 | 4096 | 4.20e6 | 0.0947 | 0.0691 | 1.37 |
| hist | 2 | 4096 | 9.8e5 | 0.0166 | 0.0161 | 1.03 |
| hist | 3 | 256 | 4.26e5 | 0.0087 | 0.0149 | 0.58 |
| hist | 3 | 4096 | 2.17e6 | 0.0322 | 0.0189 | 1.70 |
| hist | 4 | 4096 | 4.5e5 | 0.0139 | 0.0192 | 0.73 |
| hist | 5 | 4096 | 1.05e6 | 0.0408 | 0.0241 | 1.69 |
| strata S=4 top-K | 3 | 2048 | 4.26e5 | 0.0240 | 0.0320 | 0.75 |
| strata S=4 top-K | 3 | 2048 | 2.17e6 | 0.0611 | 0.0408 | 1.50 |
| strata S=32 top-K | 3 | 2048 | 4.26e5 | 0.4175 | 0.1175 | 3.55 |
| strata S=4 hist | 3 | 2048 | 4.26e5 | 0.0699 | 0.0289 | 2.42 |

Findings, and the rule in `hgsse.scan.AUTO_GPU_MIN_CANDIDATES`:

- The GPU has a fixed cost of about 15 ms per scan (upload, launch ramp-up, top-K threshold
  settling); below that both devices take 5-30 ms, so a wrong choice near the crossover
  costs milliseconds.
- The crossover is set by the candidate count and is nearly independent of M over
  M = 256-4096 (both engines scale with the words per column): top-K 2-5e6 candidates at
  k >= 3, about 1e7 at k = 2 (3e7 at M = 4096, where the CPU's k = 2 path is fastest per
  candidate); histogram about 1e6 at every k; with sample strata it falls with the number of
  counted strata S (S = 4: about 1e6 top-K, < 2e5 histogram; S = 32: < 2e5 for both).
  The plan's proposed rule on `count x M` is therefore a rule on `count` alone.
- Rule: GPU iff `topology.count(L, c)` >= 1e7 (top-K, k = 2), 4e6 (top-K, k >= 3), 1.5e6
  (histogram or `local_null`), 1.5e6 x 4 / max(S, 4) (sample strata, top-K), 2e5 (sample
  strata, histogram). When the tuner has measured both devices for the mode
  (`hgsse.tuner.throughput`, unstratified modes), the measured rates (plus the 15 ms) are
  used instead.
- Large scans: 2-7x at 1.6-3.6e7 candidates here, and the 9.5-41x (k = 3-4) and 6-14x
  (k = 5) of the M2 table above at 1e9 candidates.
