// CPU scan engine (spec §6).
//
// ScanSpec / ScanResult / Hit and the per-candidate rescoring function are shared with the
// GPU backend (M2): the GPU screens in float32, then the host recounts and rescores the
// survivors with rescore_rank() / score_columns() and applies the exact top-K rule with
// TopK below, so CPU and GPU hit lists are identical.
//
// Exact top-K rule: the top_k highest scores with score >= min_score (if set); ties broken
// by ascending rank; output sorted by (score desc, rank asc). Deterministic for any thread
// count and either path.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "core/bitmatrix.hpp"
#include "core/stats.hpp"
#include "core/strata.hpp"
#include "core/topology.hpp"

namespace hgsse {

enum class ScanPath : int { simple = 0, fast = 1 };

struct ScanSpec {
  Metric metric = Metric::g2;
  std::int64_t top_k = 100;
  bool has_min_score = false;
  double min_score = 0.0;
  bool histogram = false;
  int n_threads = 0;               // <= 0: OpenMP default
  ScanPath path = ScanPath::fast;  // CPU only
  // Fast path only, never changes results: skip the full g2 solve for candidates whose
  // cheap upper bound cannot reach the current per-thread K-th best (only when no
  // histogram is requested).
  bool g2_bound_skip = true;

  // Opt-in stratified histogram (M4 local empirical null, spec §8). Off by default; when
  // off nothing below is read and results are bit-identical to a scan without these
  // fields. When on, every evaluated candidate is also counted in the kHistBins-bin histogram
  // (same value and binning as `histogram`) of its stratum
  //   (region, maf_bin, span_bin):
  //   region   = loci[0] / strat_region_size   (first-block anchor locus)
  //   maf_bin  = min_j strat_col_maf_bin[cols[j]]   (bins must be ordered by ascending MAF,
  //              so this is the bin of the candidate's minimum-MAF column)
  //   span_bin = number of strat_span_edges <= loci[k-1] - loci[0]
  // Implies no g2 bound skipping. Integer counts, so identical across paths / threads.
  bool stratified_histogram = false;
  std::int64_t strat_region_size = 0;               // >= 1 when enabled
  const std::uint8_t* strat_col_maf_bin = nullptr;  // n_cols bytes, values < strat_n_maf_bins
  int strat_n_maf_bins = 1;                         // 1..255
  std::vector<std::int64_t> strat_span_edges;       // strictly ascending

  // M6 sample-side strata (spec §15; opt-in). nullptr = off: nothing below is read and the
  // unstratified code paths run unchanged. When set, `bits` passed to scan_cpu must be the
  // stratum-sorted matrix described by *sample_strata (see strata.hpp; validated), metric
  // must be g2, every candidate is scored by strata_score(g2_stratified(...)) (common:
  // g2_common; sum_p: -log10 p of chi^2_{n_informative}(g2_sum)), the histogram value is
  // the signed common z, and n_unidentifiable counts candidates with no informative stratum
  // (always, not only with a histogram). min_score is in units of the chosen score.
  const SampleStrata* sample_strata = nullptr;
  StrataScore strata_score = StrataScore::common;

  // M7.3 complete-case counting (spec §16.5; opt-in, CPU only, metric g2). nullptr = off:
  // nothing below is read and every other code path runs unchanged. When set, presence has
  // one column per locus (n_cols / c columns, same M and word layout as bits; stratum-sorted
  // like bits when sample_strata is set), value bits are 0 where the sample is missing, and
  // every candidate's table counts only the samples present at all k of its loci (see
  // complete_case.hpp). A table (with strata: a stratum table) is informative iff its
  // complete count is >= min_complete (with strata: >= sample_strata->min_stratum_size) and
  // it is identifiable; uninformative candidates score 0 and count in n_unidentifiable.
  const BitMatrix* presence = nullptr;
  std::int64_t min_complete = 1;

  // M12 full Tarone testability (opt-in, metric g2, not with contrast groups). false: nothing
  // below is read and every code path runs unchanged. true: every testable candidate (the
  // ones not counted in n_unidentifiable) adds a lower bound on log10 of its smallest
  // attainable exact p-value to a kTaroneBins histogram (core/tarone.hpp); candidates whose
  // p_min is provably <= tarone_alpha / (rank-space size) go to bin 0. Integer counts that
  // depend only on each candidate's table: identical across paths, thread counts and bound
  // skipping.
  bool tarone_full = false;
  double tarone_alpha = 0.05;

  // M18 enumeration pruning (CPU fast path, metric g2; never changes any output). When a
  // partial tuple's table (its first j sites; with strata: in every counted stratum, with a
  // contrast: in all but at most one group) has an empty cell, or a pair of a candidate's
  // columns has an empty 2x2 cell (k >= 3), every candidate below it is provably
  // untestable: such candidates are counted (n_evaluated, n_unidentifiable, histograms,
  // n_skipped_invalid) and offered to the top-K with score 0 exactly as an unpruned scan
  // would, without counting their tables. Off for path simple, other metrics and sample
  // strata layouts with more than 64 counted strata. ScanResult::n_pruned counts them.
  // Where the checks cost more than they save (dense data) a per-thread cost gate runs the
  // unpruned code instead (testing switch: environment HGSSE_PRUNE_GATE=0 prunes always).
  bool prune = true;
};

struct Hit {
  std::uint64_t rank = 0;
  double score = 0.0;
  std::int64_t loci[kMaxK] = {0, 0, 0, 0, 0, 0};
  std::int64_t cols[kMaxK] = {0, 0, 0, 0, 0, 0};
};

// a better than b under the exact top-K order.
inline bool hit_better(double sa, std::uint64_t ra, double sb, std::uint64_t rb) noexcept {
  return sa > sb || (sa == sb && ra < rb);
}

struct ScanResult {
  int k = 0;
  Metric metric = Metric::g2;
  std::vector<Hit> hits;                 // sorted (score desc, rank asc)
  std::uint64_t n_evaluated = 0;         // valid in-bounds candidates scored
  std::uint64_t n_skipped_invalid = 0;   // in-bounds candidates touching an invalid column
  std::vector<std::int64_t> histogram;   // kHistBins counts, empty if not requested
  double seconds = 0.0;                  // wall time of the scan itself
  int n_threads = 1;                     // threads actually used
  std::string device = "cpu";
  std::string path = "fast";
  std::uint64_t n_bound_skipped = 0;     // diagnostics: g2 solves avoided via the bound
  // g2 only (0 for other metrics), counted in every scan (M7.1; exact under bound skipping
  // and on the GPU under screening): evaluated candidates whose table is unidentifiable
  // (g2 = z = 0 by convention; they sit in the [0, 0.05) histogram bin), or, with sample
  // strata, that have no informative stratum. They cannot reject, so n_evaluated -
  // n_unidentifiable is the testable count; calibration excludes them from lambda estimates.
  std::uint64_t n_unidentifiable = 0;
  // Stratified histogram (only when spec.stratified_histogram): row-major
  // [strat_n_regions][strat_n_maf_bins][strat_n_span_bins][kHistBins].
  std::vector<std::int64_t> strat_histogram;
  std::vector<std::int64_t> strat_unidentifiable;  // [n_regions][n_maf][n_span]
  std::int64_t strat_n_regions = 0;
  int strat_n_maf_bins = 0;
  int strat_n_span_bins = 0;
  // M12 (only when spec.tarone_full): the p_min histogram and how its entries were obtained
  // (shortcut "certainly testable", exact p_min, proven lower bound).
  std::vector<std::int64_t> tarone_hist;
  std::uint64_t tarone_n_certain = 0, tarone_n_exact = 0, tarone_n_bound = 0;
  // M18 diagnostics: evaluated candidates whose table was not counted because pruning
  // proved them untestable (all are in n_unidentifiable; 0 with spec.prune off). Not
  // deterministic: a per-thread cost gate decides where checking pays (scan_cpu.cpp,
  // PruneGate); no other output depends on it.
  std::uint64_t n_pruned = 0;
  bool pair_rule = false;  // the pair table was built and used
};

// Bounded top-K accumulator (a heap whose top is the current worst kept hit).
class TopK {
 public:
  explicit TopK(std::int64_t k, bool has_min = false, double min_score = 0.0)
      : k_(k < 0 ? 0 : static_cast<std::size_t>(k)), has_min_(has_min), min_(min_score) {}

  bool full() const noexcept { return k_ > 0 && heap_.size() >= k_; }
  // Score of the current worst kept hit (only meaningful when full()).
  double worst_score() const noexcept { return heap_.front().score; }

  // Would a hit with this score and rank be kept right now?
  bool accepts(double score, std::uint64_t rank) const noexcept {
    if (k_ == 0) return false;
    if (has_min_ && !(score >= min_)) return false;
    if (heap_.size() < k_) return true;
    const Hit& w = heap_.front();
    return hit_better(score, rank, w.score, w.rank);
  }
  // True if a hit with this score would be rejected right now whatever its rank (M18: then
  // pruned zero-score candidates need not be offered one by one).
  bool rejects_all(double score) const noexcept {
    if (k_ == 0) return true;
    if (has_min_ && !(score >= min_)) return true;
    return heap_.size() >= k_ && score < heap_.front().score;
  }
  void push(const Hit& h) {
    if (!accepts(h.score, h.rank)) return;
    if (heap_.size() >= k_) {
      std::pop_heap(heap_.begin(), heap_.end(), cmp);
      heap_.back() = h;
    } else {
      heap_.push_back(h);
    }
    std::push_heap(heap_.begin(), heap_.end(), cmp);
  }
  void merge(const TopK& other) {
    for (const Hit& h : other.heap_) push(h);
  }
  // Sorted (score desc, rank asc).
  std::vector<Hit> sorted() const {
    std::vector<Hit> v = heap_;
    std::sort(v.begin(), v.end(), cmp);
    return v;
  }

 private:
  // Heap ordered so that the front is the worst: "a before b" iff a better than b.
  static bool cmp(const Hit& a, const Hit& b) noexcept {
    return hit_better(a.score, a.rank, b.score, b.rank);
  }
  std::size_t k_;
  bool has_min_;
  double min_;
  std::vector<Hit> heap_;
};

// col_valid: n_cols bytes (non-zero = valid) or nullptr (all valid). bits.n_cols must be a
// multiple of c. Throws std::invalid_argument / std::overflow_error on bad input.
ScanResult scan_cpu(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                    const Topology& topo, const ScanSpec& spec);

// Recount and rescore one candidate in double (exact integer table + metric_score); the
// function both CPU paths' results are identical to, and the GPU host uses for survivors.
// cells must hold 2^k entries.
Score score_columns(const BitMatrix& bits, const std::int64_t* cols, int k, Metric metric,
                    std::int64_t* cells);

struct Rescored {
  bool in_bounds = false;     // false: rank is a hole
  bool valid = false;         // all columns valid
  Hit hit;                    // rank, loci, cols, score
  double hist_value = 0.0;
  std::int64_t cells[64] = {};
};
// Decode rank under (L = bits.n_cols / c, c), recount and rescore. Throws
// std::invalid_argument if rank is outside the rank space.
Rescored rescore_rank(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                      const Topology& topo, Metric metric, std::uint64_t rank);

}  // namespace hgsse
