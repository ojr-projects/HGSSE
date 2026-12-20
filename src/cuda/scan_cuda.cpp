// Host side of the CUDA scan: data upload, work decomposition, the threshold / overflow
// loop and exact host rescoring of survivors. See kernels.hpp for the decomposition and
// kernels.cu for the screen's conservativeness argument.
//
// Threshold loop. Segments are generated in ascending rank order and grouped into launches
// ("batches") of contiguous rank intervals. Before a launch the threshold source S is the
// host top-K (exact CPU scores of earlier survivors):
//   top_k == 0                 -> mode None (only counts / histogram)
//   S full                     -> mode Threshold, thr = worst kept score. The comparison is
//                                 strict when every kept hit has a smaller rank than every
//                                 candidate of the launch (a later candidate with an equal
//                                 score loses the rank tie-break), non-strict otherwise.
//   S not full, min_score set  -> mode Threshold, thr = min_score, non-strict
//   otherwise                  -> mode All (every candidate is a survivor)
// thr never exceeds the final K-th best score, so no final hit is screened out.
// If more survivors arrive than the buffer holds (overflow), the buffered ones are rescored
// into a copy of S; if that raises the threshold the launch is re-run with it (non-strict,
// since S now holds candidates of this launch), otherwise the launch is split in halves by
// segments (rank order kept) or, for a single segment, by work items (non-strict). One
// segment x one item holds at most blockDim x R candidates <= capacity, so this terminates.
// Counters and histograms are only taken from launches that did not overflow, so every
// candidate is counted exactly once.
//
// Stratified histogram (spec.stratified_histogram, g2 only): a launch covers a contiguous
// rank interval, hence a contiguous range of first-site loci and of regions. Its strata
// are counted into a device scratch array covering just those regions, which is added to
// the host totals only when the launch did not overflow (like the global histogram).
//
// Sample strata (spec.sample_strata, M6): `bits` is the stratum-sorted matrix; the counted
// strata's word ranges go to the device and the strata kernels run (kernels_strata.cu). The threshold loop is unchanged; thr is in units of the chosen score. For
// strata_score = sum the kernel compares the bound on g2_sum with a per-n threshold table
// (sum_thresholds) recomputed per launch. Survivors are rescored with
// score_columns_strata (the function both CPU paths are identical to). The histogram
// kernels keep each candidate's informative tables in local memory: at most
// cudak::kMaxHistStrata counted strata; with more, a histogram scan runs on the CPU engine
// (path "cpu-fallback(...)"). Top-K scans support every layout scan_cpu accepts.

#include "cuda/scan_cuda.hpp"

#include <cuda_runtime.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/counts.hpp"
#include "core/stats.hpp"
#include "cuda/kernels.hpp"

namespace hgsse {

namespace {

static_assert(cudak::kHistBins == kHistBins && cudak::kHistTail == kHistTail &&
                  cudak::kHistInner == kHistInner,
              "GPU and CPU histogram layouts must agree");

using cudak::GroupChunk;
using cudak::Params;
using cudak::Segment;
using Clock = std::chrono::steady_clock;

double seconds_since(Clock::time_point t0) {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " + cudaGetErrorString(e));
}

template <class T>
class DevArray {
 public:
  DevArray() = default;
  ~DevArray() {
    if (p_) cudaFree(p_);
  }
  DevArray(const DevArray&) = delete;
  DevArray& operator=(const DevArray&) = delete;

  void reserve(std::size_t n) {
    if (n <= cap_ && p_) return;
    if (p_) cudaFree(p_);
    p_ = nullptr;
    cap_ = 0;
    ck(cudaMalloc(reinterpret_cast<void**>(&p_), std::max<std::size_t>(n, 1) * sizeof(T)), "cudaMalloc");
    cap_ = std::max<std::size_t>(n, 1);
  }
  void upload(const T* h, std::size_t n) {
    reserve(n);
    if (n) ck(cudaMemcpy(p_, h, n * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
  }
  void download(T* h, std::size_t n) const {
    if (n) ck(cudaMemcpy(h, p_, n * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
  }
  void zero(std::size_t n) {
    if (n) ck(cudaMemset(p_, 0, n * sizeof(T)), "cudaMemset");
  }
  T* get() const noexcept { return p_; }

 private:
  T* p_ = nullptr;
  std::size_t cap_ = 0;
};

// ---------------------------------------------------------------------------
// Work decomposition
// ---------------------------------------------------------------------------

// Work items of the last block: pattern rows grouped by their prefix (all offsets but the
// last), options = (row, last channel), chunked by R.
std::vector<GroupChunk> build_group_chunks(const Topology& topo, const RankLayout& lay, int R) {
  const int B = topo.n_blocks();
  const PatternTable& PB = topo.patterns(B - 1);
  const int kB = PB.block_size();
  const std::int64_t c = lay.c;
  const std::int64_t nq = static_cast<std::int64_t>(lay.nq);
  std::vector<GroupChunk> out;
  GroupChunk cur{};
  auto flush = [&]() {
    if (cur.n_opt > 0) out.push_back(cur);
    GroupChunk keep{};
    std::memcpy(keep.pre_off, cur.pre_off, sizeof(cur.pre_off));
    cur = keep;
  };
  auto add = [&](std::int64_t last_off, std::int64_t ch, std::int64_t local) {
    if (cur.n_opt == R) flush();
    cur.last_off[cur.n_opt] = static_cast<std::int32_t>(last_off);
    cur.last_ch[cur.n_opt] = static_cast<std::int32_t>(ch);
    cur.local[cur.n_opt] = local;
    ++cur.n_opt;
  };
  if (kB == 1) {
    for (std::int64_t ch = 0; ch < c; ++ch) add(0, ch, ch);
    flush();
    return out;
  }
  const int w = PB.width();  // kB - 1
  std::int64_t p = 0;
  while (p < PB.rows()) {
    // new group: rows sharing the first w-1 offsets
    std::int64_t e = p + 1;
    while (e < PB.rows() && std::equal(PB.row(p), PB.row(p) + (w - 1), PB.row(e))) ++e;
    cur = GroupChunk{};
    cur.pre_off[0] = 0;
    for (int j = 0; j < w - 1; ++j) cur.pre_off[1 + j] = static_cast<std::int32_t>(PB.row(p)[j]);
    for (std::int64_t r = p; r < e; ++r)
      for (std::int64_t ch = 0; ch < c; ++ch) add(PB.row(r)[w - 1], ch, r * nq + ch);
    flush();
    p = e;
  }
  return out;
}

// Segments in ascending rank order: an outer placement (blocks 0..B-2) and a run of at most
// bs last-block anchors.
class SegmentGenerator {
 public:
  SegmentGenerator(const Topology& topo, const RankLayout& lay, int bs)
      : topo_(topo), lay_(lay), bs_(bs), B_(topo.n_blocks()) {
    const PatternTable& PB = topo.patterns(B_ - 1);
    min_span_B_ = *std::min_element(PB.spans().begin(), PB.spans().end());
    stride_B_ = static_cast<std::int64_t>(lay.P[B_ - 1] * lay.nq);
  }

  std::int64_t stride_B() const noexcept { return stride_B_; }

  // Next segment with at most min(bs, max_n) anchors (max_n >= 1).
  bool next(Segment& s, std::int64_t max_n) {
    if (!have_ || cur_ > hi_) {
      if (!advance()) return false;
      have_ = true;
    }
    s = Segment{};
    s.aB0 = static_cast<std::int32_t>(cur_);
    s.n = static_cast<std::int32_t>(
        std::min<std::int64_t>(std::min<std::int64_t>(bs_, std::max<std::int64_t>(max_n, 1)), hi_ - cur_ + 1));
    s.rank0 = ro_ + (cur_ - origin_) * stride_B_;
    for (int j = 0; j < cudak::kMaxK - 1; ++j) s.outer[j] = outer_[j];
    cur_ += s.n;
    return true;
  }

 private:
  // last-block anchor range for an outer placement ending at `last` (gap constraint of the
  // last block), clipped so that at least the shortest pattern fits.
  bool set_range(std::int64_t last, std::int64_t ro) {
    const GapSpec& g = topo_.gap(B_ - 1);
    const std::int64_t L = lay_.L;
    origin_ = last + g.gap_min;
    const std::int64_t reach = g.bounded() ? std::min(g.gap_max, L - 1) : L - 1;
    hi_ = std::min(last + reach, L - 1 - min_span_B_);
    if (origin_ > hi_) return false;
    cur_ = origin_;
    ro_ = ro;
    return true;
  }

  bool advance() {
    const std::int64_t L = lay_.L;
    const std::int64_t nq = static_cast<std::int64_t>(lay_.nq);
    if (B_ == 1) {
      if (done1_) return false;
      done1_ = true;
      origin_ = 0;
      hi_ = L - 1 - min_span_B_;
      cur_ = 0;
      ro_ = 0;
      return hi_ >= 0;
    }
    const PatternTable& P1 = topo_.patterns(0);
    const std::int64_t nP1 = P1.rows();
    const int k1 = P1.block_size();
    if (B_ == 2) {
      const std::int64_t PBnq = static_cast<std::int64_t>(lay_.P[1]) * nq;
      const std::int64_t G2 = static_cast<std::int64_t>(lay_.G[1]);
      while (a1_ < L) {
        while (p1_ < nP1) {
          const std::int64_t p = p1_++;
          const std::int64_t last1 = a1_ + P1.span(p);
          if (last1 >= L) continue;
          if (!set_range(last1, (a1_ * nP1 + p) * G2 * PBnq)) continue;
          outer_[0] = static_cast<std::int32_t>(a1_);
          for (int j = 0; j < k1 - 1; ++j) outer_[1 + j] = static_cast<std::int32_t>(a1_ + P1.row(p)[j]);
          return true;
        }
        p1_ = 0;
        ++a1_;
      }
      return false;
    }
    // B == 3
    const PatternTable& P2 = topo_.patterns(1);
    const std::int64_t nP2 = P2.rows();
    const int k2 = P2.block_size();
    const std::int64_t G2 = static_cast<std::int64_t>(lay_.G[1]);
    const std::int64_t G3 = static_cast<std::int64_t>(lay_.G[2]);
    const std::int64_t P3nq = static_cast<std::int64_t>(lay_.P[2]) * nq;
    const std::int64_t gmin2 = topo_.gap(1).gap_min;
    while (a1_ < L) {
      while (p1_ < nP1) {
        const std::int64_t last1 = a1_ + P1.span(p1_);
        if (last1 < L) {
          while (g2_ < G2) {
            const std::int64_t a2 = last1 + gmin2 + g2_;
            if (a2 >= L) break;
            while (p2_ < nP2) {
              const std::int64_t p = p2_++;
              const std::int64_t last2 = a2 + P2.span(p);
              if (last2 >= L) continue;
              const std::int64_t base = ((a1_ * nP1 + p1_) * G2 + g2_) * nP2 + p;
              if (!set_range(last2, base * G3 * P3nq)) continue;
              outer_[0] = static_cast<std::int32_t>(a1_);
              for (int j = 0; j < k1 - 1; ++j) outer_[1 + j] = static_cast<std::int32_t>(a1_ + P1.row(p1_)[j]);
              outer_[k1] = static_cast<std::int32_t>(a2);
              for (int j = 0; j < k2 - 1; ++j) outer_[k1 + 1 + j] = static_cast<std::int32_t>(a2 + P2.row(p)[j]);
              return true;
            }
            p2_ = 0;
            ++g2_;
          }
        }
        g2_ = 0;
        p2_ = 0;
        ++p1_;
      }
      p1_ = 0;
      ++a1_;
    }
    return false;
  }

  const Topology& topo_;
  const RankLayout& lay_;
  int bs_;
  int B_;
  std::int64_t min_span_B_ = 0;
  std::int64_t stride_B_ = 0;
  bool have_ = false;
  bool done1_ = false;
  std::int64_t a1_ = 0, p1_ = 0, g2_ = 0, p2_ = 0;
  std::int64_t origin_ = 0, hi_ = -1, cur_ = 0, ro_ = 0;
  std::int32_t outer_[cudak::kMaxK - 1] = {0, 0, 0, 0, 0};
};

// ---------------------------------------------------------------------------
// The scan
// ---------------------------------------------------------------------------

struct Threshold {
  int mode = cudak::kModeAll;
  double thr = 0.0;
  bool strict = false;
};

class CudaScanner {
 public:
  CudaScanner(const BitMatrix& bits, std::int64_t c, const std::uint8_t* valid,
              const Topology& topo, const ScanSpec& spec, const CudaScanOptions& opt,
              CudaScanStats& st)
      : bits_(bits), c_(c), valid_(valid), topo_(topo), spec_(spec), opt_(opt), st_(st),
        L_(static_cast<std::int64_t>(bits.n_cols()) / c), k_(topo.k()),
        M_(static_cast<std::int64_t>(bits.M())), lay_(topo.layout(L_, c)),
        top_(spec.top_k, spec.has_min_score, spec.min_score) {
    nt_ = opt.host_threads > 0 ? opt.host_threads : omp_get_max_threads();
    strat_ = spec.stratified_histogram;
    want_hist_ = spec.histogram || strat_;  // the stratified kernels also fill the global one
    variant_ = want_hist_ ? 0 : opt.variant;
    R_ = cudak::kernel_R(k_, static_cast<int>(spec.metric), variant_);
    ss_ = spec.sample_strata;
    mtot_ = M_;
    if (ss_) {
      // Validated by scan_cuda(); eps_abs uses the total sample count, as the CPU's margin.
      variant_ = 0;
      R_ = cudak::kernel_R_strata(k_, want_hist_);
      mtot_ = 0;
      for (int h = 0; h < ss_->n_strata(); ++h) {
        mtot_ += ss_->size[static_cast<std::size_t>(h)];
        if (ss_->active(h)) {
          cudak::StratumRange r{};
          r.w0 = static_cast<std::int32_t>(2 * ss_->word_off[static_cast<std::size_t>(h)]);
          r.nw = static_cast<std::int32_t>((ss_->size[static_cast<std::size_t>(h)] + 31) / 32);
          r.size = static_cast<std::int32_t>(ss_->size[static_cast<std::size_t>(h)]);
          r.group = ss_->has_groups() ? ss_->group[static_cast<std::size_t>(h)] : 0;  // M9
          ss_ranges_.push_back(r);
        }
      }
      contrast_ = spec.strata_score == StrataScore::contrast;
      if (contrast_ && !ss_ranges_.empty()) {
        // M9c: the largest cell first (its observed log contrast anchors the kernel's stage-1
        // contrast bound); the order of the cells changes no score.
        std::size_t big = 0;
        for (std::size_t i = 1; i < ss_ranges_.size(); ++i)
          if (ss_ranges_[i].size > ss_ranges_[big].size) big = i;
        std::rotate(ss_ranges_.begin(), ss_ranges_.begin() + static_cast<std::ptrdiff_t>(big),
                    ss_ranges_.begin() + static_cast<std::ptrdiff_t>(big) + 1);
      }
    }
    bs_ = std::clamp(opt.block_threads, 32, 256) / 32 * 32;
    // One work unit (one segment x one item) appends at most bs_ * R_ survivors.
    cap_ = std::max<std::int64_t>(opt.capacity, static_cast<std::int64_t>(bs_) * R_);
  }

  ScanResult run() {
    const auto t0 = Clock::now();
    ScanResult res;
    res.k = k_;
    res.metric = spec_.metric;
    res.device = "cuda";
    res.path = "gpu";
    res.n_threads = nt_;
    if (want_hist_) hist_.assign(kHistBins, 0);
    if (strat_) setup_strata();
    st_.histogram_exact = spec_.metric != Metric::g2;
    st_.histogram_fraction = 1.0;

    if (lay_.total > 0) {
      setup();
      st_.setup_seconds = seconds_since(t0);
      scan_all();
    }
    res.hits = top_.sorted();
    res.n_evaluated = n_eval_;
    res.n_skipped_invalid = n_skip_;
    res.n_unidentifiable = n_unid_;
    if (spec_.histogram) res.histogram = hist_;
    if (strat_) {
      res.strat_histogram = std::move(strat_hist_);
      res.strat_unidentifiable = std::move(strat_unid_);
      res.strat_n_regions = strat_n_regions_;
      res.strat_n_maf_bins = spec_.strat_n_maf_bins;
      res.strat_n_span_bins = strat_n_span_;
    }
    res.seconds = seconds_since(t0);
    return res;
  }

 private:
  // Validation as in scan_cpu, plus the GPU's limits (g2 only, <= kMaxSpanEdges edges).
  void setup_strata() {
    if (spec_.metric != Metric::g2)
      throw std::invalid_argument("scan_cuda: the stratified histogram is implemented for g2 only");
    if (spec_.strat_region_size < 1) throw std::invalid_argument("strat_region_size must be >= 1");
    if (spec_.strat_n_maf_bins < 1 || spec_.strat_n_maf_bins > 255)
      throw std::invalid_argument("strat_n_maf_bins must be in [1, 255]");
    if (!spec_.strat_col_maf_bin) throw std::invalid_argument("strat_col_maf_bin is required");
    for (std::size_t j = 0; j < bits_.n_cols(); ++j)
      if (spec_.strat_col_maf_bin[j] >= spec_.strat_n_maf_bins)
        throw std::invalid_argument("strat_col_maf_bin value out of range");
    for (std::size_t i = 1; i < spec_.strat_span_edges.size(); ++i)
      if (spec_.strat_span_edges[i] <= spec_.strat_span_edges[i - 1])
        throw std::invalid_argument("strat_span_edges must be strictly ascending");
    if (spec_.strat_span_edges.size() > static_cast<std::size_t>(cudak::kMaxSpanEdges))
      throw std::invalid_argument("scan_cuda: at most " + std::to_string(cudak::kMaxSpanEdges) +
                                  " span edges are supported on the GPU");
    strat_n_span_ = static_cast<int>(spec_.strat_span_edges.size() + 1);
    strat_n_regions_ = L_ == 0 ? 0 : (L_ + spec_.strat_region_size - 1) / spec_.strat_region_size;
    strat_per_region_ = static_cast<std::size_t>(spec_.strat_n_maf_bins) *
                        static_cast<std::size_t>(strat_n_span_);  // strata per region
    const double total = static_cast<double>(strat_n_regions_) *
                         static_cast<double>(strat_per_region_) * kHistBins;
    if (total > static_cast<double>(std::int64_t{1} << 26))
      throw std::invalid_argument("stratified histogram too large (> 2^26 bins); use larger "
                                  "regions or fewer MAF / span bins");
    strat_hist_.assign(static_cast<std::size_t>(strat_n_regions_) * strat_per_region_ * kHistBins, 0);
    strat_unid_.assign(static_cast<std::size_t>(strat_n_regions_) * strat_per_region_, 0);
  }

  // First-site locus range [lo, hi] of segments [s0, s1) (non-decreasing in rank order).
  std::pair<std::int64_t, std::int64_t> locus0_range(std::int64_t s0, std::int64_t s1) const {
    const Segment& a = segs_host_[static_cast<std::size_t>(s0)];
    const Segment& b = segs_host_[static_cast<std::size_t>(s1 - 1)];
    const bool outer = k_ - topo_.patterns(topo_.n_blocks() - 1).block_size() > 0;
    const std::int64_t lo = outer ? a.outer[0] : a.aB0;
    const std::int64_t hi = outer ? b.outer[0] : static_cast<std::int64_t>(b.aB0) + b.n - 1;
    return {lo, hi};
  }

  void setup() {
    ck(cudaSetDevice(opt_.device), "cudaSetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, opt_.device), "cudaGetDeviceProperties");
    st_.device_name = prop.name;
    n_sm_ = prop.multiProcessorCount;

    // Words: 32-bit, word-major, device column dc = channel * L + locus; zero column at NC.
    const std::int64_t NC = c_ * L_;
    ncp_ = NC + 1;
    nw_ = static_cast<std::int32_t>((M_ + 31) / 32);
    const std::size_t nwords = static_cast<std::size_t>(nw_) * static_cast<std::size_t>(ncp_);
    std::size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    if (nwords * 4 + (std::size_t{64} << 20) > free_b)
      throw std::runtime_error("scan_cuda: bit matrix does not fit in free device memory");
    {
      std::vector<std::uint32_t> hw(nwords, 0u);
#pragma omp parallel for num_threads(nt_) schedule(static)
      for (std::int64_t j = 0; j < NC; ++j) {
        const std::int64_t locus = j / c_, ch = j % c_;
        const std::int64_t dc = ch * L_ + locus;
        const std::uint64_t* src = bits_.col(static_cast<std::size_t>(j));
        for (std::int32_t w = 0; w < nw_; ++w)
          hw[static_cast<std::size_t>(w) * static_cast<std::size_t>(ncp_) + static_cast<std::size_t>(dc)] =
              static_cast<std::uint32_t>(src[w >> 1] >> ((w & 1) * 32));
      }
      words_.upload(hw.data(), nwords);
    }
    {
      std::vector<std::uint8_t> hv(static_cast<std::size_t>(ncp_), 0);
      for (std::int64_t j = 0; j < NC; ++j) {
        const std::int64_t dc = (j % c_) * L_ + j / c_;
        hv[static_cast<std::size_t>(dc)] = valid_ ? (valid_[j] != 0) : 1;
      }
      valid_dev_.upload(hv.data(), hv.size());
    }
    if (spec_.metric == Metric::coinfo) {
      std::vector<double> tab(static_cast<std::size_t>(M_) + 1);
      for (std::int64_t n = 0; n <= M_; ++n) tab[static_cast<std::size_t>(n)] = nlog2n(n);
      nlog2n_.upload(tab.data(), tab.size());
      log2N_ = std::log2(static_cast<double>(M_));
    }
    gcs_host_ = build_group_chunks(topo_, lay_, R_);
    gcs_.upload(gcs_host_.data(), gcs_host_.size());
    nqp_ = 1;
    for (int j = 0; j < k_ - 1; ++j) nqp_ *= c_;
    n_items_ = static_cast<std::int64_t>(gcs_host_.size()) * nqp_;

    counters_.reserve(4);
    if (ss_) {
      ss_dev_.upload(ss_ranges_.data(), ss_ranges_.size());
      if (spec_.strata_score == StrataScore::sum_p) ss_thr_dev_.reserve(ss_ranges_.size() + 1);
    }
    if (strat_) {
      // MAF bin per device column (dc = channel * L + locus); the zero column gets bin 0
      // (it is never part of an evaluated candidate).
      std::vector<std::uint8_t> hm(static_cast<std::size_t>(ncp_), 0);
      for (std::int64_t j = 0; j < NC; ++j)
        hm[static_cast<std::size_t>((j % c_) * L_ + j / c_)] = spec_.strat_col_maf_bin[j];
      strat_maf_dev_.upload(hm.data(), hm.size());
    }
    surv_.reserve(static_cast<std::size_t>(cap_));
    if (contrast_) surv_bound_.reserve(static_cast<std::size_t>(cap_));
    if (opt_.debug_verify) {
      surv_cells_.reserve(static_cast<std::size_t>(cap_) * 64);
      surv_val_.reserve(static_cast<std::size_t>(cap_) * 4);
    }
    if (want_hist_) hist_dev_.reserve(kHistBins);
  }

  void scan_all() {
    SegmentGenerator gen(topo_, lay_, bs_);
    stride_B_ = gen.stride_B();
    // First launch: small enough that it cannot overflow while every candidate survives
    // (top-K not yet full), and big enough to fill the top-K; later launches grow towards
    // target_launch_seconds.
    //
    // Segments always span up to bs_ last-block anchors (one CUDA thread each). A batch of
    // segments larger than the launch budget is launched in slices of its work items
    // instead (M7.1): limiting the anchors per segment to budget / stride_B, as before, left
    // most threads of every block idle whenever one anchor carries many candidates (large
    // pattern tables), e.g. 1 of 256 threads busy per block for k = 5, W = 40 at small L.
    std::int64_t budget;
    if (opt_.initial_batch > 0) budget = opt_.initial_batch;
    else if (spec_.top_k == 0) budget = std::int64_t{1} << 24;
    else budget = std::clamp<std::int64_t>(64 * spec_.top_k, 1 << 14, std::max<std::int64_t>(cap_ / 2, 1 << 14));
    const std::int64_t max_segs = 1 << 20;
    const std::int64_t sB = std::max<std::int64_t>(stride_B_, 1);
    auto adapt = [&](std::int64_t est, double dt, std::uint64_t ov0, std::uint64_t surv0) {
      // Next launch size: aim for target_launch_seconds, grow at most 4x, shrink on overflow
      // or when survivors crowd the buffer.
      const std::uint64_t surv = st_.n_survivors - surv0;
      if (st_.n_overflows > ov0) {
        budget = std::max<std::int64_t>(budget / 2, 1 << 12);
      } else if (static_cast<std::int64_t>(surv) < cap_ / 8) {
        const double rate = static_cast<double>(est) / std::max(dt, 1e-6);
        const double want = rate * opt_.target_launch_seconds;
        budget = static_cast<std::int64_t>(std::clamp(want, static_cast<double>(budget) / 2.0,
                                                      static_cast<double>(budget) * 4.0));
        budget = std::max<std::int64_t>(budget, 1 << 12);
      }
    };
    Segment s;
    bool more = gen.next(s, bs_);
    while (more) {
      segs_host_.clear();
      std::int64_t est = 0;
      while (more && est < budget && static_cast<std::int64_t>(segs_host_.size()) < max_segs) {
        segs_host_.push_back(s);
        est += static_cast<std::int64_t>(s.n) * sB;
        more = gen.next(s, bs_);
      }
      segs_.upload(segs_host_.data(), segs_host_.size());
      const std::int64_t nseg = static_cast<std::int64_t>(segs_host_.size());
      // Item slices of about `budget` candidates (one slice when the batch fits).
      std::int64_t i0 = 0;
      while (i0 < n_items_) {
        const double per_item = static_cast<double>(est) / static_cast<double>(n_items_);
        const std::int64_t want = std::max<std::int64_t>(
            1, static_cast<std::int64_t>(static_cast<double>(budget) / per_item));
        // A remainder under half a slice joins this slice (no tiny tail launches).
        const std::int64_t i1 = n_items_ - i0 < want + want / 2 ? n_items_ : i0 + want;
        const auto tb = Clock::now();
        const std::uint64_t ov0 = st_.n_overflows;
        const std::uint64_t surv0 = st_.n_survivors;
        // Strict ties only for a launch whose candidates all follow every kept hit in rank
        // order: the first slice of a batch (later slices interleave with earlier ones).
        process(0, nseg, i0, i1, i0 == 0);
        adapt(static_cast<std::int64_t>(per_item * static_cast<double>(i1 - i0)), seconds_since(tb), ov0, surv0);
        i0 = i1;
      }
    }
  }

  Threshold make_threshold(const TopK& src, bool strict_ok, bool src_has_launch) const {
    Threshold t;
    if (spec_.top_k == 0) {
      t.mode = cudak::kModeNone;
    } else if (opt_.debug_screen_all) {
      t.mode = cudak::kModeAll;
    } else if (src.full()) {
      t.mode = cudak::kModeThreshold;
      t.thr = src.worst_score();
      t.strict = strict_ok && !src_has_launch;
    } else if (spec_.has_min_score) {
      t.mode = cudak::kModeThreshold;
      t.thr = spec_.min_score;
      t.strict = false;
    } else {
      t.mode = cudak::kModeAll;
    }
    return t;
  }

  static bool improved(const TopK& now, const TopK& before) {
    if (!now.full()) return false;
    if (!before.full()) return true;
    return now.worst_score() > before.worst_score();
  }

  // One kernel launch; returns the number of survivors appended (may exceed capacity).
  std::uint64_t launch(std::int64_t s0, std::int64_t s1, std::int64_t i0, std::int64_t i1,
                       const Threshold& th, std::array<unsigned long long, 4>& cnt) {
    Params p;
    p.words = words_.get();
    p.ncp = ncp_;
    p.nw = nw_;
    p.valid = valid_dev_.get();
    p.L = static_cast<std::int32_t>(L_);
    p.c = static_cast<std::int32_t>(c_);
    p.M = static_cast<std::int32_t>(M_);
    p.k = k_;
    p.kB = topo_.patterns(topo_.n_blocks() - 1).block_size();
    p.ku = k_ - p.kB;
    p.zero_col = ncp_ - 1;
    p.segs = segs_.get() + s0;
    p.n_segs = s1 - s0;
    p.gcs = gcs_.get();
    p.nqp = nqp_;
    p.item0 = i0;
    p.n_items = i1 - i0;
    p.strideB = stride_B_;
    p.metric = static_cast<int>(spec_.metric);
    p.mode = th.mode;
    p.strict = th.strict ? 1 : 0;
    p.histogram = want_hist_ ? 1 : 0;
    p.debug = opt_.debug_verify ? 1 : 0;
    p.thr = th.thr;
    {
      // thr * (1 - margin), rounded down to float (never above the exact threshold).
      const double tl = th.thr - std::max(opt_.margin, 0.0) * std::fabs(th.thr);
      float f = static_cast<float>(tl);
      if (!(tl >= -static_cast<double>(std::numeric_limits<float>::max())))
        f = -std::numeric_limits<float>::infinity();
      else if (static_cast<double>(f) > tl)
        f = std::nextafter(f, -std::numeric_limits<float>::infinity());
      p.thr_lo = f;
    }
    p.eps_abs = static_cast<float>(1e-9 + 1e-11 * static_cast<double>(mtot_));
    p.log2N = log2N_;
    p.nlog2n = nlog2n_.get();
    p.counters = counters_.get();
    p.surv_rank = surv_.get();
    p.capacity = cap_;
    p.surv_cells = opt_.debug_verify ? surv_cells_.get() : nullptr;
    p.surv_value = opt_.debug_verify ? surv_val_.get() : nullptr;
    p.surv_bound = contrast_ ? surv_bound_.get() : nullptr;
    p.hist = want_hist_ ? hist_dev_.get() : nullptr;
    if (strat_) {
      const auto [lo, hi] = locus0_range(s0, s1);
      launch_region0_ = lo / spec_.strat_region_size;
      launch_n_regions_ = hi / spec_.strat_region_size - launch_region0_ + 1;
      const std::size_t ns = static_cast<std::size_t>(launch_n_regions_) * strat_per_region_;
      strat_hist_dev_.reserve(ns * kHistBins);
      strat_unid_dev_.reserve(ns);
      strat_hist_dev_.zero(ns * kHistBins);
      strat_unid_dev_.zero(ns);
      p.strat_hist = strat_hist_dev_.get();
      p.strat_unid = strat_unid_dev_.get();
      p.strat_maf = strat_maf_dev_.get();
      p.strat_region0 = launch_region0_;
      p.strat_region_size = static_cast<std::int32_t>(spec_.strat_region_size);
      p.strat_n_maf = spec_.strat_n_maf_bins;
      p.strat_n_span = strat_n_span_;
      for (int i = 0; i + 1 < strat_n_span_; ++i)
        p.strat_span_edges[i] = static_cast<std::int32_t>(std::min<std::int64_t>(
            spec_.strat_span_edges[static_cast<std::size_t>(i)], std::numeric_limits<std::int32_t>::max()));
    }

    if (ss_) {
      p.ss = ss_dev_.get();
      p.ss_n = static_cast<std::int32_t>(ss_ranges_.size());
      p.ss_score = spec_.strata_score == StrataScore::sum_p      ? 1
                   : spec_.strata_score == StrataScore::contrast ? 2
                                                                 : 0;
      if (p.ss_score == 1 && th.mode == cudak::kModeThreshold) {
        sum_thresholds(th.thr);
        ss_thr_dev_.upload(ss_thr_host_.data(), ss_thr_host_.size());
        p.ss_sum_thr = ss_thr_dev_.get();
      }
    }

    counters_.zero(4);
    if (want_hist_) hist_dev_.zero(kHistBins);
    const std::int64_t total = p.n_segs * p.n_items;
    const std::int64_t grid = std::max<std::int64_t>(1, std::min<std::int64_t>(total, static_cast<std::int64_t>(n_sm_) * 64));
    const auto t0 = Clock::now();
    const int err = cudak::launch_scan(p, bs_, grid, variant_, nullptr);
    ck(static_cast<cudaError_t>(err), "kernel launch");
    ck(cudaDeviceSynchronize(), "kernel execution");
    st_.kernel_seconds += seconds_since(t0);
    ++st_.n_launches;
    counters_.download(cnt.data(), 4);
    return cnt[0];
  }

  // Sample strata, strata_score = sum: ss_thr_host_[n] (n = 0..n_active) = a float x_n such
  // that every g2_sum < x_n scores below thr' = thr - margin |thr| with n informative strata
  // (score(x, n) = -chi2_log10_sf(x, n), clamped at 0, is increasing in x for fixed n; x_n is
  // the lower end of a bisection bracket [lo, hi] with score(lo) < thr' <= score(hi), rounded
  // down to float). thr' <= 0: every candidate may reach it (-inf). Entry 0 is unused (n = 0
  // scores exactly 0 and is compared exactly).
  void sum_thresholds(double thr) {
    const std::size_t S = ss_ranges_.size();
    ss_thr_host_.assign(S + 1, -std::numeric_limits<float>::infinity());
    const double tp = thr - std::max(opt_.margin, 0.0) * std::fabs(thr);
    if (!(tp > 0.0)) return;
    auto score = [](double x, int n) {
      const double lp = chi2_log10_sf(x, n);
      return lp < 0.0 ? -lp : 0.0;
    };
#pragma omp parallel for num_threads(nt_) schedule(dynamic, 4)
    for (std::int64_t n = 1; n <= static_cast<std::int64_t>(S); ++n) {
      const int df = static_cast<int>(n);
      double lo = 0.0, hi = std::max(1.0, static_cast<double>(df));
      bool found = false;
      for (int i = 0; i < 200; ++i) {
        if (score(hi, df) >= tp) {
          found = true;
          break;
        }
        lo = hi;
        hi *= 2.0;
        if (hi > 1e300) break;
      }
      float f;
      if (!found) {
        f = std::numeric_limits<float>::max();
      } else {
        for (int i = 0; i < 200 && hi - lo > 1e-12 * hi; ++i) {
          const double mid = 0.5 * (lo + hi);
          if (score(mid, df) >= tp) hi = mid;
          else lo = mid;
        }
        f = static_cast<float>(lo);
        if (static_cast<double>(f) > lo) f = std::nextafter(f, -std::numeric_limits<float>::infinity());
      }
      ss_thr_host_[static_cast<std::size_t>(n)] = f;
    }
  }

  // Recount and rescore survivors on the host; push them into `into`. With `seen` (overflow
  // rescoring), ranks already in `seen` are skipped and the rest are added to it, so a
  // threshold source never holds a candidate twice.
  void rescore(std::size_t n, TopK& into, bool verify,
               std::unordered_set<std::uint64_t>* seen = nullptr) {
    ranks_host_.resize(n);
    surv_.download(ranks_host_.data(), n);
    if (contrast_) {
      bound_host_.resize(n);
      surv_bound_.download(bound_host_.data(), n);
    }
    if (seen) {
      std::size_t m = 0;
      for (std::size_t i = 0; i < n; ++i)
        if (seen->insert(ranks_host_[i]).second) {
          if (contrast_) bound_host_[m] = bound_host_[i];
          ranks_host_[m++] = ranks_host_[i];
        }
      n = m;
      ranks_host_.resize(n);
      if (contrast_) bound_host_.resize(n);
    }
    if (verify) {
      cells_host_.resize(n * 64);
      val_host_.resize(n * 4);
      surv_cells_.download(cells_host_.data(), n * 64);
      surv_val_.download(val_host_.data(), n * 4);
    }
    const auto t0 = Clock::now();
    std::uint64_t n_bad = 0;
    std::string first_bad;
    // M9c contrast: survivors are rescored in descending order of their screen value (a
    // certified upper bound on the exact score) in chunks; once `into` cannot be entered by a
    // candidate whose bound is below lo(threshold) (the kernel's thr_lo rule against the
    // current K-th best exact score, or min_score while not full), the rest is skipped: their
    // exact scores are below the threshold, so `into` ends exactly as with every survivor.
    // Debug verification rescores everything. Other scans: one chunk in survivor order.
    order_.resize(n);
    for (std::size_t i = 0; i < n; ++i) order_[i] = i;
    const bool ordered = contrast_ && !verify;
    if (ordered)
      std::stable_sort(order_.begin(), order_.end(),
                       [&](std::size_t a, std::size_t b) { return bound_host_[a] > bound_host_[b]; });
    const std::size_t chunk = ordered ? std::max<std::size_t>(512, 64 * static_cast<std::size_t>(nt_)) : std::max<std::size_t>(n, 1);
    std::size_t pos0 = 0;
    while (pos0 < n) {
      if (ordered) {
        bool can = true;
        if (into.full()) can = !(bound_host_[order_[pos0]] < float_lo(into.worst_score()));
        else if (spec_.has_min_score) can = !(bound_host_[order_[pos0]] < float_lo(spec_.min_score));
        if (!can) {
          st_.n_rescore_skipped += n - pos0;
          break;
        }
      }
      const std::size_t pos1 = std::min(n, pos0 + chunk);
      rescore_range(pos0, pos1, into, verify, n_bad, first_bad);
      pos0 = pos1;
    }
    st_.rescore_seconds += seconds_since(t0);
    if (verify) st_.n_verified += n;
    if (n_bad)
      throw std::runtime_error("scan_cuda: " + std::to_string(n_bad) + " survivor check(s) failed; first: " + first_bad);
  }

  // thr - margin |thr| rounded down to float (the kernel's thr_lo).
  float float_lo(double thr) const {
    const double tl = thr - std::max(opt_.margin, 0.0) * std::fabs(thr);
    float f = static_cast<float>(tl);
    if (!(tl >= -static_cast<double>(std::numeric_limits<float>::max())))
      f = -std::numeric_limits<float>::infinity();
    else if (static_cast<double>(f) > tl)
      f = std::nextafter(f, -std::numeric_limits<float>::infinity());
    return f;
  }

  // Rescore survivors order_[pos0..pos1) into `into` (OpenMP over the range).
  void rescore_range(std::size_t pos0, std::size_t pos1, TopK& into, bool verify, std::uint64_t& n_bad,
                     std::string& first_bad) {
    const std::size_t n = pos1 - pos0;
    const int nt = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(nt_), std::max<std::size_t>(1, n / 64)));
#pragma omp parallel num_threads(nt)
    {
      TopK local(spec_.top_k, spec_.has_min_score, spec_.min_score);
      std::int64_t cells[64];
      std::vector<std::int64_t> scells(ss_ ? static_cast<std::size_t>(ss_->n_strata()) << k_ : 0);
      StratSolver solver;
      ContrastSolver csolver;  // M9
      std::uint64_t bad = 0;
      std::string msg;
#pragma omp for schedule(dynamic, 64)
      for (std::size_t pos = pos0; pos < pos1; ++pos) {
        const std::size_t i = order_[pos];
        Hit h;
        h.rank = ranks_host_[i];
        const bool inb = topo_.decode(lay_, h.rank, h.loci, h.cols);
        bool ok = inb;
        if (ok && valid_)
          for (int j = 0; j < k_; ++j) ok = ok && valid_[h.cols[j]];
        if (!ok) {
          if (++bad == 1) msg = "survivor rank " + std::to_string(h.rank) + " is a hole or invalid";
          continue;
        }
        if (ss_ && spec_.strata_score == StrataScore::contrast) {
          // M9: score_columns_contrast, with the intermediate result kept for the checks.
          cell_tables_stratified(bits_, *ss_, h.cols, k_, scells.data(), false);
          const ContrastResult g = csolver.solve(scells.data(), *ss_, k_, nullptr, false);
          h.score = contrast_score(g).score;
          if (verify) {
            // v0 = screen value >= g2_contrast, v1 = U >= g2_sum, v2 = stage-1 primal bound
            // >= g2_het over all cells (M9c), v3 = informative cells; the stored bound = v0.
            const double v0 = val_host_[i * 4], v1 = val_host_[i * 4 + 1], v2 = val_host_[i * 4 + 2],
                         v3 = val_host_[i * 4 + 3];
            const bool testable = g.n_groups_informative >= 2;
            if (!(g.g2_contrast <= v0) || !(g.g2_sum <= v1) || (testable && !(g.g2_het <= v2)) ||
                v3 != static_cast<double>(g.n_cells_informative) ||
                !(static_cast<double>(bound_host_[i]) == v0)) {
              if (++bad == 1)
                msg = "contrast screen check failed at rank " + std::to_string(h.rank) +
                      ": g2_contrast=" + std::to_string(g.g2_contrast) + " g2_sum=" +
                      std::to_string(g.g2_sum) + " g2_het=" + std::to_string(g.g2_het) +
                      " n_inf=" + std::to_string(g.n_cells_informative) +
                      " gpu v0=" + std::to_string(v0) + " v1=" + std::to_string(v1) +
                      " v2=" + std::to_string(v2) + " n_inf=" + std::to_string(v3);
            }
            if (opt_.debug_rows) {
#pragma omp critical(hgsse_debug_rows)
              {
                const double* v = &val_host_[i * 4];
                opt_.debug_rows->insert(opt_.debug_rows->end(),
                                        {static_cast<double>(h.rank), h.score, g.z, v[0], v[1], v[2], v[3]});
              }
            }
          }
          local.push(h);
          continue;
        }
        if (ss_) {
          // score_columns_strata, with the intermediate result kept for the checks.
          cell_tables_stratified(bits_, *ss_, h.cols, k_, scells.data(), false);
          const StratG2Result g = solver.solve(scells.data(), ss_->n_strata(), k_, ss_->min_stratum_size);
          const StratScore s = strata_score(g, spec_.strata_score);
          h.score = s.score;
          if (verify) {
            // v0 = screen value (stage 1 and 2: >= g2_common or g2_sum), v1 = U >= g2_sum,
            // v2 = float z (histogram kernels), v3 = n_informative.
            const double v0 = val_host_[i * 4], v1 = val_host_[i * 4 + 1], v3 = val_host_[i * 4 + 3];
            const double need0 = spec_.strata_score == StrataScore::common ? g.g2_common : g.g2_sum;
            if (!(need0 <= v0) || !(g.g2_sum <= v1) || v3 != static_cast<double>(g.n_informative)) {
              if (++bad == 1)
                msg = "strata screen check failed at rank " + std::to_string(h.rank) +
                      ": g2_common=" + std::to_string(g.g2_common) + " g2_sum=" +
                      std::to_string(g.g2_sum) + " n_inf=" + std::to_string(g.n_informative) +
                      " gpu v0=" + std::to_string(v0) + " v1=" + std::to_string(v1) +
                      " n_inf=" + std::to_string(v3);
            }
            if (opt_.debug_rows) {
#pragma omp critical(hgsse_debug_rows)
              {
                const double* v = &val_host_[i * 4];
                opt_.debug_rows->insert(opt_.debug_rows->end(),
                                        {static_cast<double>(h.rank), s.score, s.hist_value, v[0], v[1], v[2], v[3]});
              }
            }
          }
          local.push(h);
          continue;
        }
        const Score s = score_columns(bits_, h.cols, k_, spec_.metric, cells);
        h.score = s.score;
        if (verify) {
          const std::int32_t* gc = &cells_host_[i * 64];
          const double v0 = val_host_[i * 4], v1 = val_host_[i * 4 + 1];
          if (spec_.metric != Metric::parity)
            for (int x = 0; x < (1 << k_); ++x)
              if (gc[x] != cells[x]) {
                if (++bad == 1) msg = "GPU table differs from CPU table at rank " + std::to_string(h.rank);
                break;
              }
          if (spec_.metric == Metric::g2) {
            if (!(s.score <= v0) || !(s.score <= v1)) {
              if (++bad == 1)
                msg = "g2 screen bound below CPU score at rank " + std::to_string(h.rank) +
                      ": cpu=" + std::to_string(s.score) + " cheap=" + std::to_string(v0) +
                      " refined=" + std::to_string(v1);
            }
          } else if (!(v0 == s.score)) {
            if (++bad == 1)
              msg = "GPU score differs from CPU score at rank " + std::to_string(h.rank);
          }
        }
        if (verify && opt_.debug_rows) {
#pragma omp critical(hgsse_debug_rows)
          {
            const double* v = &val_host_[i * 4];
            opt_.debug_rows->insert(opt_.debug_rows->end(),
                                    {static_cast<double>(h.rank), s.score, s.hist_value, v[0], v[1], v[2], v[3]});
          }
        }
        local.push(h);
      }
#pragma omp critical
      {
        into.merge(local);
        n_bad += bad;
        if (bad && first_bad.empty()) first_bad = msg;
      }
    }
  }

  void process(std::int64_t s0, std::int64_t s1, std::int64_t i0, std::int64_t i1, bool strict_ok) {
    TopK src = top_;
    bool src_has_launch = false;
    std::unordered_set<std::uint64_t> seen;  // candidates of this launch already in src
    std::array<unsigned long long, 4> cnt{};
    while (true) {
      const Threshold th = make_threshold(src, strict_ok, src_has_launch);
      const double ks0 = st_.kernel_seconds;
      const std::uint64_t n = launch(s0, s1, i0, i1, th, cnt);
      if (std::getenv("HGSSE_CUDA_TRACE"))
        std::fprintf(stderr, "launch segs[%lld,%lld) items[%lld,%lld) rank0=%lld mode=%d thr=%.6g strict=%d n=%llu eval=%llu kernel=%.4fs\n",
                     (long long)s0, (long long)s1, (long long)i0, (long long)i1,
                     (long long)segs_host_[static_cast<std::size_t>(s0)].rank0, th.mode, th.thr,
                     (int)th.strict, (unsigned long long)n, cnt[1], st_.kernel_seconds - ks0);
      if (static_cast<std::int64_t>(n) <= cap_) {
        rescore(static_cast<std::size_t>(n), top_, opt_.debug_verify);
        st_.n_survivors += n;
        n_eval_ += cnt[1];
        n_skip_ += cnt[2];
        n_unid_ += cnt[3];
        if (want_hist_) {
          std::vector<unsigned long long> h(kHistBins);
          hist_dev_.download(h.data(), kHistBins);
          for (int i = 0; i < kHistBins; ++i) hist_[static_cast<std::size_t>(i)] += static_cast<std::int64_t>(h[static_cast<std::size_t>(i)]);
        }
        if (strat_) {
          const std::size_t ns = static_cast<std::size_t>(launch_n_regions_) * strat_per_region_;
          const std::size_t off = static_cast<std::size_t>(launch_region0_) * strat_per_region_;
          scratch_.resize(ns * kHistBins);
          strat_hist_dev_.download(scratch_.data(), ns * kHistBins);
          for (std::size_t i = 0; i < ns * kHistBins; ++i)
            strat_hist_[off * kHistBins + i] += static_cast<std::int64_t>(scratch_[i]);
          scratch_.resize(ns);
          strat_unid_dev_.download(scratch_.data(), ns);
          for (std::size_t i = 0; i < ns; ++i) strat_unid_[off + i] += static_cast<std::int64_t>(scratch_[i]);
        }
        return;
      }
      ++st_.n_overflows;
      if (th.mode != cudak::kModeNone && !opt_.debug_screen_all) {
        TopK cand = src;
        rescore(static_cast<std::size_t>(cap_), cand, false, &seen);
        st_.n_overflow_rescored += static_cast<std::uint64_t>(cap_);
        if (improved(cand, src)) {
          src = std::move(cand);
          src_has_launch = true;
          continue;
        }
      }
      ++st_.n_splits;
      if (s1 - s0 > 1) {
        const std::int64_t mid = s0 + (s1 - s0) / 2;
        process(s0, mid, i0, i1, strict_ok);
        process(mid, s1, i0, i1, strict_ok);
        return;
      }
      if (i1 - i0 > 1) {
        const std::int64_t mid = i0 + (i1 - i0) / 2;
        process(s0, s1, i0, mid, false);
        process(s0, s1, mid, i1, false);
        return;
      }
      throw std::logic_error("scan_cuda: a single work unit overflowed the survivor buffer");
    }
  }

  const BitMatrix& bits_;
  std::int64_t c_;
  const std::uint8_t* valid_;
  const Topology& topo_;
  const ScanSpec& spec_;
  const CudaScanOptions& opt_;
  CudaScanStats& st_;
  std::int64_t L_;
  int k_;
  std::int64_t M_;
  RankLayout lay_;
  TopK top_;
  std::int64_t cap_;
  int nt_ = 1;
  int variant_ = 0;
  int R_ = 1;
  int bs_ = 256;
  int n_sm_ = 1;

  std::int64_t ncp_ = 0;
  std::int32_t nw_ = 0;
  std::int64_t nqp_ = 1;
  std::int64_t n_items_ = 0;
  std::int64_t stride_B_ = 0;
  double log2N_ = 0.0;

  DevArray<std::uint32_t> words_;
  DevArray<std::uint8_t> valid_dev_;
  DevArray<double> nlog2n_;
  DevArray<GroupChunk> gcs_;
  DevArray<Segment> segs_;
  DevArray<unsigned long long> counters_;
  DevArray<unsigned long long> surv_;
  DevArray<std::int32_t> surv_cells_;
  DevArray<double> surv_val_;
  DevArray<unsigned long long> hist_dev_;
  DevArray<unsigned long long> strat_hist_dev_;
  DevArray<unsigned long long> strat_unid_dev_;
  DevArray<std::uint8_t> strat_maf_dev_;
  DevArray<cudak::StratumRange> ss_dev_;
  DevArray<float> ss_thr_dev_;
  DevArray<float> surv_bound_;                // M9c contrast: screen value per survivor

  std::vector<GroupChunk> gcs_host_;
  std::vector<Segment> segs_host_;
  std::vector<unsigned long long> ranks_host_;
  std::vector<std::int32_t> cells_host_;
  std::vector<double> val_host_;
  std::vector<float> bound_host_;
  std::vector<std::size_t> order_;
  bool contrast_ = false;

  std::uint64_t n_eval_ = 0, n_skip_ = 0, n_unid_ = 0;
  std::vector<std::int64_t> hist_;
  bool strat_ = false, want_hist_ = false;
  int strat_n_span_ = 1;
  std::int64_t strat_n_regions_ = 0;
  std::size_t strat_per_region_ = 1;
  std::int64_t launch_region0_ = 0, launch_n_regions_ = 0;
  std::vector<std::int64_t> strat_hist_, strat_unid_;
  std::vector<unsigned long long> scratch_;
  const SampleStrata* ss_ = nullptr;          // M6 sample strata (nullptr = off)
  std::vector<cudak::StratumRange> ss_ranges_;  // counted strata
  std::vector<float> ss_thr_host_;
  std::int64_t mtot_ = 0;                     // samples (with strata: sum of stratum sizes)
};

}  // namespace

int cuda_device_count() noexcept {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();  // clear the sticky-free error state
    return 0;
  }
  return n;
}

std::string cuda_device_name(int device) {
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
  return prop.name;
}

ScanResult scan_cuda(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                     const Topology& topo, const ScanSpec& spec, const CudaScanOptions& opt,
                     CudaScanStats* stats) {
  // Same argument checks (and messages) as scan_cpu.
  if (c < 1) throw std::invalid_argument("c must be >= 1");
  if (bits.n_cols() % static_cast<std::size_t>(c) != 0)
    throw std::invalid_argument("n_cols must be a multiple of c");
  if (spec.top_k < 0) throw std::invalid_argument("top_k must be >= 0");
  if (spec.has_min_score && std::isnan(spec.min_score))
    throw std::invalid_argument("min_score must not be NaN");
  if (opt.capacity < 1) throw std::invalid_argument("capacity must be >= 1");
  if (!(opt.margin >= 0.0 && opt.margin < 1.0)) throw std::invalid_argument("margin must be in [0, 1)");
  const std::int64_t L = static_cast<std::int64_t>(bits.n_cols()) / c;
  if (L > std::numeric_limits<std::int32_t>::max() - 1 || bits.M() > (std::size_t{1} << 30))
    throw std::invalid_argument("scan_cuda: L and M must be below 2^30");
  CudaScanStats local_stats;
  CudaScanStats& st = stats ? *stats : local_stats;
  st = CudaScanStats{};
  if (bits.M() == 0) {
    // Degenerate (every table is all-zero); the CPU defines the semantics. M18: the GPU
    // path ignores ScanSpec::prune, also in its CPU fallbacks (n_pruned stays 0).
    ScanSpec cs = spec;
    cs.prune = false;
    ScanResult r = scan_cpu(bits, c, col_valid, topo, cs);
    r.device = "cuda";
    r.path = "cpu-fallback(M=0)";
    return r;
  }
  topo.layout(L, c);  // validates (overflow_error for rank spaces >= 2^63)
  if (spec.sample_strata) {
    // As scan_cpu (same messages), plus the GPU's limit for histogram scans.
    if (spec.metric != Metric::g2) throw std::invalid_argument("sample strata need metric g2");
    validate_strata(bits, *spec.sample_strata);
    const SampleStrata& ss = *spec.sample_strata;
    if ((spec.strata_score == StrataScore::contrast) != ss.has_groups())
      throw std::invalid_argument("strata_score 'contrast' needs (and needs only) contrast groups "
                                  "in the sample strata");
    if (spec.strata_score == StrataScore::contrast && (spec.histogram || spec.stratified_histogram))
      throw std::invalid_argument("scan_cuda: a contrast scan with a histogram is CPU-only");
    int n_active = 0;
    for (int h = 0; h < ss.n_strata(); ++h) n_active += ss.active(h) ? 1 : 0;
    const bool hist = spec.histogram || spec.stratified_histogram;
    const char* why = nullptr;
    if (n_active == 0) why = "cpu-fallback(no counted stratum)";
    else if (hist && n_active > cudak::kMaxHistStrata)
      why = "cpu-fallback(histogram with more than 64 counted strata)";
    if (why) {
      ScanSpec cs = spec;
      cs.prune = false;  // M18: ignored on the GPU path
      ScanResult r = scan_cpu(bits, c, col_valid, topo, cs);
      r.device = "cuda";
      r.path = why;
      return r;
    }
  }
  CudaScanner sc(bits, c, col_valid, topo, spec, opt, st);
  return sc.run();
}

}  // namespace hgsse
