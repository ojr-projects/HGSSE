// Host/device interface of the CUDA scan kernels (plain C++17 PODs, no CUDA headers).
//
// The work decomposition (see scan_cuda.cpp for how the host builds it):
//
//   * The k sites of a candidate are split into the `ku` "outer" sites (all blocks but the
//     last; uniform across one CUDA block) and the kB sites of the last block, anchored at a_B.
//   * A Segment is one outer placement (outer loci fixed) plus a contiguous run of at most
//     blockDim last-block anchors a_B = aB0 .. aB0 + n - 1; thread t of the CUDA block takes
//     a_B = aB0 + t. Segments are generated in ascending rank order and cover disjoint,
//     ascending rank intervals. For a single-block topology ku = 0 and a_B is a_1.
//   * A GroupChunk is a set of at most R "last-site options" that share the last block's
//     prefix sites (pattern rows that agree on all but their last offset). An option is
//     (last offset, last channel); the k-1 prefix sites' channels come from the item's
//     prefix-channel combo qp. Item index = gc * nqp + qp, nqp = c^(k-1).
//   * rank(candidate) = seg.rank0 + t * strideB + gc.local[r] + qp * c, where
//     gc.local[r] = p_B * c^k + last_channel. No divisions per candidate.
//
// Device data layout: 32-bit words, word-major ("transposed"): word w of device column dc is
// words[w * ncp + dc], with dc = channel * L + locus (consecutive loci of one channel are
// adjacent, so a warp's loads are coalesced). Column dc = zero_col is all zeros (dummy
// operand for options that are out of bounds or invalid).
#pragma once

#include <cstdint>

namespace hgsse {
namespace cudak {

constexpr int kMaxK = 6;
constexpr int kMaxR = 16;
constexpr int kHistInner = 480;  // histogram layout: see hgsse::hist_bin (core/stats.hpp)
constexpr int kHistTail = 50;
constexpr int kHistBins = kHistInner + 2 * kHistTail + 2;  // 582
constexpr int kMaxSpanEdges = 31;  // stratified histogram: at most 32 span bins on the GPU

enum : int { kMetricG2 = 0, kMetricCoinfo = 1, kMetricParity = 2 };
// kModeNone: no candidate can be a hit (top_k == 0): only count / histogram.
// kModeAll: every candidate is a survivor (top-K not yet full and no min_score).
// kModeThreshold: survivors are candidates that may beat `thr` (see Params).
enum : int { kModeNone = 0, kModeAll = 1, kModeThreshold = 2 };

struct Segment {
  std::int64_t rank0;              // rank of (outer digits, a_B = aB0, p_B = 0, q = 0)
  std::int32_t aB0;                // first last-block anchor
  std::int32_t n;                  // number of anchors (<= blockDim)
  std::int32_t outer[kMaxK - 1];   // loci of the ku outer sites
  std::int32_t pad;
};

struct GroupChunk {
  std::int32_t pre_off[kMaxK];     // offsets (from a_B) of the kB-1 last-block prefix sites
  std::int32_t n_opt;              // options used (<= R of the kernel)
  std::int32_t last_off[kMaxR];    // offset (from a_B) of the last site, per option
  std::int32_t last_ch[kMaxR];     // channel of the last site, per option
  std::int64_t local[kMaxR];       // p_B * c^k + last channel, per option
};

struct Params {
  // data
  const unsigned int* words = nullptr;   // 32-bit words (word-major, see above)
  std::int64_t ncp = 0;            // device columns incl. the zero column (word-row stride)
  std::int32_t nw = 0;             // 32-bit words per column actually scanned (ceil(M/32))
  const unsigned char* valid = nullptr;  // per device column
  std::int32_t L = 0, c = 1, M = 0, k = 0, ku = 0, kB = 0;
  std::int64_t zero_col = 0;
  // work
  const Segment* segs = nullptr;
  std::int64_t n_segs = 0;
  const GroupChunk* gcs = nullptr;
  std::int64_t nqp = 1;            // c^(k-1)
  std::int64_t item0 = 0, n_items = 0;   // item range of this launch
  std::int64_t strideB = 0;        // rank step per a_B step
  // screening
  int metric = kMetricG2;
  int mode = kModeAll;
  int strict = 0;                  // exact metrics: pass iff score > thr (else >=)
  int histogram = 0;
  int debug = 0;                   // record cells and screen values of survivors
  double thr = 0.0;                // exact threshold (double, from the host top-K)
  float thr_lo = 0.0f;             // g2: thr * (1 - margin), rounded down to float
  float eps_abs = 0.0f;            // g2: allowance for the CPU's own double rounding
  double log2N = 0.0;              // coinfo: std::log2(M) from the host
  const double* nlog2n = nullptr;  // coinfo: hgsse::nlog2n(n) for n = 0..M (host values)
  // outputs
  unsigned long long* counters = nullptr;  // [0] survivors appended, [1] evaluated, [2] skipped,
                                           // [3] unidentifiable g2 tables (every g2 kernel)
  unsigned long long* surv_rank = nullptr;
  std::int64_t capacity = 0;
  std::int32_t* surv_cells = nullptr;      // debug: capacity x 64
  double* surv_value = nullptr;            // debug: capacity x 4 (screen values)
  unsigned long long* hist = nullptr;      // kHistBins, or null
  // Stratified histogram (g2 only; see ScanSpec in core/scan_cpu.hpp for the stratum
  // definition). strat_hist == nullptr: off, and the kernels that run are the ones without
  // any stratum code (template parameter STRAT = false). Counts go to a scratch array that
  // covers only the regions [strat_region0, strat_region0 + n) touched by this launch:
  // strat_hist[((region - strat_region0) * n_maf + maf_bin) * n_span + span_bin][kHistBins]
  // and strat_unid[((region - strat_region0) * n_maf + maf_bin) * n_span + span_bin].
  unsigned long long* strat_hist = nullptr;
  unsigned long long* strat_unid = nullptr;
  const unsigned char* strat_maf = nullptr;  // MAF bin per device column (dc)
  std::int64_t strat_region0 = 0;
  std::int32_t strat_region_size = 1;
  std::int32_t strat_n_maf = 1;
  std::int32_t strat_n_span = 1;             // number of span edges + 1 (<= kMaxSpanEdges + 1)
  std::int32_t strat_span_edges[kMaxSpanEdges] = {};  // strictly ascending, clamped to int32
};

// Kernel organisation (benchmarking knob; results are identical for every variant):
//   0 = default: prefix reuse, register-blocked over R last-site options with the R per k
//       that measured fastest (R = 4 for k = 3..6, 8 for k = 2 and for parity; see
//       bench/RESULTS.md)
//   1..5 = force R = 1, 2, 4, 8, 16 (R = 1: no reuse of the prefix monomials across
//       options; for g2 R = 8 only for k <= 4 and R = 16 only for k <= 3)
// Variants are instantiated for g2 and parity; coinfo and the histogram kernels always use
// variant 0. Returns a cudaError_t value (0 on success).
int launch_scan(const Params& p, int block_threads, std::int64_t grid_blocks, int variant,
                void* stream);

// Options per GroupChunk that the given variant's kernel consumes (R) for this k.
int kernel_R(int k, int metric, int variant);

}  // namespace cudak
}  // namespace hgsse
