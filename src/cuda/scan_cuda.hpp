// CUDA scan engine (spec §6 GPU bullet, milestones M2/M3). Same contract as scan_cpu:
// identical hits (ranks, loci, columns, scores), n_evaluated and n_skipped_invalid.
//
// The GPU screens every candidate (float32 certified upper bound for g2, bit-identical
// double values for coinfo / parity) against a threshold tau that is fixed within a launch
// and raised between launches to the current K-th best exact score; survivors go to a
// bounded device buffer. On overflow the launch is re-run with a higher tau or split into
// smaller launches (results unaffected). The host recounts and rescores every survivor
// with the CPU double code (score_columns) and applies the exact top-K rule with TopK.
// See kernels.cu for the conservativeness argument of the screen.
//
// This header has no CUDA dependency; it is only compiled when HGSSE_HAS_CUDA.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/bitmatrix.hpp"
#include "core/scan_cpu.hpp"
#include "core/topology.hpp"

namespace hgsse {

struct CudaScanOptions {
  int device = 0;                          // CUDA device ordinal
  int block_threads = 256;                 // threads per block (= last-block anchors per segment)
  std::int64_t capacity = 1 << 20;         // survivor buffer entries (raised to at least
                                           // block_threads x R, one work unit)
  double margin = 1e-3;                    // relative screen margin (g2): tau * (1 - margin)
  std::int64_t initial_batch = 0;          // first launch size in rank-space candidates (0: auto)
  double target_launch_seconds = 0.15;     // launches are sized towards this duration
  int host_threads = 0;                    // OpenMP threads for host rescoring (<= 0: default)
  int variant = 0;                         // kernel organisation (benchmarks), see kernels.hpp
  bool debug_verify = false;               // check GPU tables / screen values of survivors
  bool debug_screen_all = false;           // every candidate is a survivor (with debug_verify:
                                           // verifies every candidate)
  // debug_verify only: if set, one row of 7 doubles per verified survivor is appended:
  // (rank, cpu score, cpu histogram value, gpu v0, v1, v2, v3) where for g2 v0 = cheap bound,
  // v1 = refined bound, v2 = float G2 estimate, v3 = float delta; else v0 = v1 = gpu score.
  std::vector<double>* debug_rows = nullptr;
};

struct CudaScanStats {
  std::uint64_t n_survivors = 0;           // survivors rescored on the host (final launches)
  std::uint64_t n_overflow_rescored = 0;   // rescored only to raise tau after an overflow
  std::uint64_t n_launches = 0;
  std::uint64_t n_overflows = 0;
  std::uint64_t n_splits = 0;
  std::uint64_t n_verified = 0;            // debug_verify: survivors checked
  std::uint64_t n_rescore_skipped = 0;     // contrast (M9c): survivors not rescored because
                                           // their screen bound cannot enter the top-K
  double kernel_seconds = 0.0;
  double rescore_seconds = 0.0;
  double setup_seconds = 0.0;
  bool histogram_exact = false;            // true for coinfo / parity, false for g2
  double histogram_fraction = 1.0;         // every candidate is binned
  std::string device_name;
};

// Throws std::invalid_argument / std::overflow_error like scan_cpu, std::runtime_error on
// CUDA errors or (debug_verify) a failed check.
ScanResult scan_cuda(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                     const Topology& topo, const ScanSpec& spec,
                     const CudaScanOptions& opt = CudaScanOptions{},
                     CudaScanStats* stats = nullptr);

// Number of usable CUDA devices (0 if the runtime or driver is unavailable).
int cuda_device_count() noexcept;
std::string cuda_device_name(int device);

}  // namespace hgsse
