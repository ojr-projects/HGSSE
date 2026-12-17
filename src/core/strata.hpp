// Sample-side stratified k-way interaction test (spec §15, M6).
//
// Layout (§15.2). Samples are reordered so that each stratum occupies a contiguous,
// word-aligned range of every column of the packed matrix: stratum h holds words
// [word_off[h], word_off[h] + n_words[h]) of each column, its samples are the low size[h]
// bits of that range, and every other bit of the range (the stratum's tail padding) is zero.
// Per-stratum AND-monomial counts are then popcounts over word ranges: no masks and no
// extra popcounts compared with an unstratified scan. The mapping back to the original
// sample order is irrelevant to every statistic (tables are counts).
//
// Statistic (§15.1; executable definition: hgsse.reference.g2_stratified, whose comments
// define every edge case). Strata below min_stratum_size or with an unidentifiable table are
// uninformative and contribute nothing. g2_sum = sum_h G2_h (df = n_informative),
// g2_common = 1-df LRT of one shared k-way contrast theta with all lower-order terms free
// per stratum, g2_het = g2_sum - g2_common (df = n_informative - 1), z = sign(theta) *
// sqrt(g2_common). theta_hat = +-inf when every informative stratum is separated in the same
// direction (limit: g2_common = g2_sum, g2_het = 0). One informative stratum reproduces the
// unstratified g2() bit for bit.
#pragma once

#include <cstdint>
#include <vector>

#include "core/bitmatrix.hpp"

namespace hgsse {

inline constexpr int kMaxSampleStrata = 1024;
inline constexpr std::int64_t kDefaultMinStratumSize = 20;

// Word layout of a stratum-sorted BitMatrix (all vectors have n_strata entries).
struct SampleStrata {
  std::vector<std::int64_t> word_off;  // first word of stratum h within every column
  std::vector<std::int64_t> n_words;   // words of stratum h (= ceil(size[h] / 64))
  std::vector<std::int64_t> size;      // samples in stratum h
  std::int64_t min_stratum_size = kDefaultMinStratumSize;

  int n_strata() const noexcept { return static_cast<int>(size.size()); }
  // Strata the scan counts at all (size >= max(1, min_stratum_size)); the others are
  // uninformative by definition and are skipped.
  bool active(int h) const noexcept {
    const std::int64_t n = size[static_cast<std::size_t>(h)];
    return n > 0 && n >= min_stratum_size;
  }
};

// Throws std::invalid_argument unless the layout fits bits: 1..kMaxSampleStrata strata,
// ascending non-overlapping ranges inside used_words(), n_words == ceil(size / 64), and every
// padding bit of every stratum's range zero in every column (the padding-zero invariant).
void validate_strata(const BitMatrix& bits, const SampleStrata& st);

// A stratum-sorted copy of a BitMatrix and its layout.
struct StratifiedBits {
  BitMatrix bits;                       // M = 64 * total words; samples at position[m]
  SampleStrata layout;
  std::vector<std::int64_t> position;   // position[m] = bit index of original sample m
};

// labels: M entries in [0, n_strata) (original sample order). Within a stratum samples keep
// their original relative order. n_strata in [1, kMaxSampleStrata]; empty strata allowed.
StratifiedBits stratify_bits(const BitMatrix& src, const std::int32_t* labels, int n_strata,
                             std::int64_t min_stratum_size, int n_threads = 0);

// Per-stratum cell tables, row-major (n_strata, 2^k). all_strata = false leaves inactive
// strata (see SampleStrata::active) as zero rows (what the scan does); true counts them.
void cell_tables_stratified(const BitMatrix& bits, const SampleStrata& st,
                            const std::int64_t* cols, int k, std::int64_t* cells,
                            bool all_strata = false);

struct StratG2Result {
  double g2_common = 0.0;
  double theta = 0.0;   // theta_hat (natural-log k-way contrast); +-inf possible
  double z = 0.0;       // sign(theta) sqrt(g2_common)
  double g2_sum = 0.0;
  double g2_het = 0.0;
  int n_informative = 0;
  bool theta_infinite = false;
};

// Optional per-stratum outputs (each n_strata entries; any pointer may be null).
struct StratDetail {
  double* g2 = nullptr;            // G2_h (0 if uninformative)
  double* delta_null = nullptr;    // delta_h(0)
  double* delta_common = nullptr;  // delta_h(theta_hat)
  double* theta_obs = nullptr;     // f_h(0) (+-inf for one-sided zeros, NaN if uninformative)
  std::uint8_t* informative = nullptr;
};

// Reusable scratch for g2_stratified (avoids allocations in the scan loop).
class StratSolver {
 public:
  StratG2Result solve(const std::int64_t* cells, int n_strata, int k,
                      std::int64_t min_stratum_size, StratDetail* detail = nullptr);
  // Number of informative strata (cheap: no logs).
  static int n_informative(const std::int64_t* cells, int n_strata, int k,
                           std::int64_t min_stratum_size) noexcept;

  // Two-phase use (scan skipping): prepare() runs the per-stratum null fits (G2_h,
  // delta_h(0)) and returns n_informative and g2_sum; common_bound() is then an upper bound
  // on g2_common; finish() completes exactly what solve() returns. cells must stay valid.
  int prepare(const std::int64_t* cells, int n_strata, int k, std::int64_t min_stratum_size);
  double g2_sum() const noexcept { return g2_sum_; }
  // Each stratum's profile deviance P_h(theta) = 2 [l_h(theta) - l_h(0)] is concave with
  // P_h(0) = 0, P_h'(0) = 2 delta_h(0) and max G2_h, so
  //   g2_common = max_theta sum_h P_h(theta) <= max_theta sum_h min(G2_h, 2 delta_h(0) theta)
  // (concave piecewise linear; evaluated at its breakpoints). Returns g2_sum when
  // n_informative > 64 (no O(S^2) work).
  double common_bound() const noexcept;
  StratG2Result finish(StratDetail* detail = nullptr);

 private:
  const std::int64_t* cells_ = nullptr;
  int S_ = 0, k_ = 0;
  double g2_sum_ = 0.0, z_single_ = 0.0;
  std::vector<int> idx_;
  std::vector<double> c_, lo_, hi_, d0_, g2h_, tobs_, guess_;
};

StratG2Result g2_stratified(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size, StratDetail* detail = nullptr);

// Upper bound on g2_sum (hence on g2_common) for scan skipping: sum over informative strata
// of g2_upper_bound (refined = g2_upper_bound_refined). +inf if no bound is available.
double g2_stratified_upper_bound(const std::int64_t* cells, int n_strata, int k,
                                 std::int64_t min_stratum_size, bool refined) noexcept;

// Exact conditional two-sided log10 p of the common effect (§15.1; convolution of the
// per-stratum §4.5 distributions in log space). 0 if no stratum is informative; one
// informative stratum: exactly exact_log10_p of its table.
double exact_log10_p_stratified(const std::int64_t* cells, int n_strata, int k,
                                std::int64_t min_stratum_size);

// log10 of the chi^2_df survival function (df = 1: asymptotic_log10_p exactly; df <= 0: 0).
double chi2_log10_sf(double x, int df);

// Scan score rules: common -> g2_common; sum_p -> -log10 p of chi^2_{n_inf}(g2_sum).
enum class StrataScore : int { common = 0, sum_p = 1 };

struct StratScore {
  double score = 0.0;
  double hist_value = 0.0;  // signed common z
  int n_informative = 0;
};
StratScore strata_score(const StratG2Result& r, StrataScore rule) noexcept;

// Recount (per-stratum tables of the stratum-sorted bits) and rescore one candidate: the
// function both CPU scan paths are identical to; the GPU host should use it for survivors.
// cells must hold n_strata * 2^k entries.
StratScore score_columns_strata(const BitMatrix& bits, const SampleStrata& st,
                                const std::int64_t* cols, int k, StrataScore rule,
                                std::int64_t* cells, StratSolver& solver);

}  // namespace hgsse
