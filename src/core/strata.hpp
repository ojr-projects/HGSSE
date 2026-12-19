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
#include <limits>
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
  // M9 group contrast (plan §18; opt-in). Empty: no contrast. Otherwise one entry per
  // stratum: the stratum is a (group x sample-stratum) cell of group group[h] in
  // [0, n_groups), or -1 for a cell left out of the contrast (its sample stratum lacks one
  // of the groups); such cells are never counted.
  std::vector<std::int32_t> group;
  int n_groups = 0;

  int n_strata() const noexcept { return static_cast<int>(size.size()); }
  bool has_groups() const noexcept { return !group.empty(); }
  // Strata the scan counts at all (size >= max(1, min_stratum_size), and not a left-out
  // contrast cell); the others are uninformative by definition and are skipped.
  bool active(int h) const noexcept {
    const std::int64_t n = size[static_cast<std::size_t>(h)];
    if (!group.empty() && group[static_cast<std::size_t>(h)] < 0) return false;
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

// M11: the same p by one of two computations (docs/STATISTICS.md "Exact stratified p:
// tilted computation").
//   convolution: the per-stratum supports convolved pairwise in log space (the M6 code,
//                O(support^2)); used whenever the predicted number of pair terms
//                sum_h |running support| * |support_h| is at most `switch_pairs`, so small and
//                rare tables are bit-identical to the M6 result.
//   tilted:      exponentially tilted, truncated linear-space convolutions centred on the
//                observed point and on the far crossing of the two-sided rule, with an
//                a-posteriori bound on the truncation and rounding error that is enforced
//                (truncation tightened until the bound is <= kExactTiltedMaxLnError in ln p);
//                when it cannot be certified the convolution is used (counted as a fallback).
// One informative stratum: exact_log10_p of its table (method closed). The error bound does
// not include the rounding of the per-point log weights (sums of lgamma), which both
// computations share.
enum class StratExactMethod : int { automatic = 0, convolution = 1, tilted = 2 };
inline constexpr double kExactTiltedSwitchPairs = 1.0e6;
// 2e-9 in ln p = 8.7e-10 in log10 p (the M11 requirement is <= 1e-9 in log10). The
// rounding part of the bound grows with sum_h |window_h| (about 1e-14 per stratum at
// M / S = 200, k = 2), so thousands of strata need this headroom.
inline constexpr double kExactTiltedMaxLnError = 2.0e-9;
struct StratExactResult {
  double log10_p = 0.0;
  int method = 0;            // 0 closed form / none informative, 1 convolution, 2 tilted
  bool fallback = false;     // tilted requested or chosen but not certified: convolution used
  double error_bound = 0.0;  // tilted: proven bound on |ln p_computed - ln p| (see above)
  double pair_terms = 0.0;   // predicted pair terms of the convolution
  int n_windows = 0;         // tilted convolutions computed
};
StratExactResult exact_stratified(const std::int64_t* cells, int n_strata, int k,
                                  std::int64_t min_stratum_size,
                                  StratExactMethod method = StratExactMethod::automatic,
                                  double switch_pairs = kExactTiltedSwitchPairs);
// Process-wide counters of the computations used (closed, convolution, tilted, fallback).
void exact_stratified_counters(std::int64_t out[4]) noexcept;
void reset_exact_stratified_counters() noexcept;

// M11: conditional score statistic of the common effect (annotation only). For every
// informative stratum, E_h and V_h are the mean and variance of u under its exact conditional
// null law P_h(u) ∝ prod_x 1 / (c^h_x - u s_x)! (u = 0 is the observed table);
//   z = sum_h E_h / sqrt(sum_h V_h)   (= (t_obs - E t) / sd t for t = sum_x s_x c_x; same sign
//   as theta), log10_p = log10 of 2 Phi(-|z|).
// Moments are summed over the points with ln P_h >= max - 50 (the rest is < e^-50 relative,
// bounded geometrically). mfc = mean over informative strata of the smallest fitted null cell
// min_x (c^h_x - delta_h(0) s_x) (needs delta_null: delta_h(0) per stratum, as StratDetail).
struct CondScore {
  double z = 0.0;
  double log10_p = 0.0;
  double sum_mean = 0.0;
  double sum_var = 0.0;
  int n_informative = 0;
};
CondScore conditional_score(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size);
double mean_min_fitted_cell(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size, const double* delta_null);

// log10 of the chi^2_df survival function (df = 1: asymptotic_log10_p exactly; df <= 0: 0).
double chi2_log10_sf(double x, int df);

// Scan score rules: common -> g2_common; sum_p -> -log10 p of chi^2_{n_inf}(g2_sum);
// contrast -> g2_contrast (M9; needs SampleStrata::group).
enum class StrataScore : int { common = 0, sum_p = 1, contrast = 2 };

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

// ---------------------------------------------------------------------------
// M9 group contrast (plan §18). Executable definition: hgsse.reference.g2_contrast.
//
// The strata of the layout are (group x sample-stratum) cells; SampleStrata::group[h] is the
// group of cell h (-1: left out). A cell is informative under the M6 rule (size >=
// min_stratum_size and identifiable table). A group is informative if at least one of its
// cells is. Null: one k-way term theta shared by every informative cell, all lower-order
// terms free per cell; alternative: one theta_g per group (shared by the group's cells).
//   g2_contrast = sum_g g2_common(cells of g) - g2_common(all cells)
//               = g2_het(all cells) - sum_g g2_het(cells of g)      (computed this way),
// df = n_groups_informative - 1. A candidate with fewer than two informative groups is
// untestable for the contrast: every statistic 0, counted as unidentifiable by scans.
// Without sample strata (one cell per group) g2_contrast is g2_het with the groups as strata.
// theta_g = the group's g2_common MLE (one cell: its observed log contrast; +-inf under
// separation in the same direction in every informative cell of the group; NaN when the
// group is not informative). For two groups (reference = group 0):
//   theta_diff = theta_1 - theta_0, z = sign(theta_diff) sqrt(g2_contrast) (0 if NaN).
// For more groups z = sqrt(g2_contrast) (unsigned; histograms are not supported).
// ---------------------------------------------------------------------------
struct ContrastResult {
  double g2_contrast = 0.0;
  double z = 0.0;
  double theta_diff = std::numeric_limits<double>::quiet_NaN();
  int n_groups_informative = 0;
  int df = 0;
  int n_cells_informative = 0;
  double g2_sum = 0.0;        // sum of the informative cells' G2
  double g2_common = 0.0;     // null-model fit over all informative cells (1 df vs theta = 0)
  double theta_common = 0.0;  // its theta_hat
  double g2_het = 0.0;        // its heterogeneity (g2_het over all informative cells; M9c)
};

// Optional per-group outputs (n_groups entries each; any pointer may be null).
struct ContrastDetail {
  double* theta = nullptr;              // theta_g (NaN if the group is not informative)
  double* g2 = nullptr;                 // g2_common within the group (1-df test of theta_g = 0)
  std::int32_t* n_informative = nullptr;  // informative cells of the group
  std::int64_t* table = nullptr;        // (n_groups, 2^k) group table: sum of its counted cells
};

class ContrastSolver {
 public:
  // cells: (n_strata, 2^k) rows in layout order (rows of left-out cells are ignored). With
  // need_thetas = false the per-group fits that the score does not need are skipped (groups
  // with one informative cell), and z is unsigned; the score is identical.
  ContrastResult solve(const std::int64_t* cells, const SampleStrata& st, int k,
                       ContrastDetail* detail = nullptr, bool need_thetas = true);
  // Informative groups (cheap: no logs).
  static int n_groups_informative(const std::int64_t* cells, const SampleStrata& st, int k) noexcept;
  // Two-phase use (scan skipping): prepare() gathers the cells and runs the per-cell null
  // fits; returns the number of informative groups; g2_sum() >= g2_contrast; finish() then
  // completes exactly what solve() returns.
  int prepare(const std::int64_t* cells, const SampleStrata& st, int k);
  double g2_sum() const noexcept { return all_.g2_sum(); }
  ContrastResult finish(ContrastDetail* detail = nullptr, bool need_thetas = true);

 private:
  StratSolver all_, grp_;
  const SampleStrata* st_ = nullptr;
  int k_ = 0, ng_inf_ = 0;
  std::vector<std::int64_t> buf_;
  std::vector<int> off_, cnt_, ninf_;
};

// Scan score of a contrast result: score g2_contrast, hist_value z, n_informative = number of
// informative groups (the candidate is untestable when < 2).
StratScore contrast_score(const ContrastResult& r) noexcept;

// Recount and score one candidate by the contrast (the function both CPU paths and the GPU
// host's rescoring are identical to). cells: n_strata * 2^k entries.
StratScore score_columns_contrast(const BitMatrix& bits, const SampleStrata& st,
                                  const std::int64_t* cols, int k, std::int64_t* cells,
                                  ContrastSolver& solver, bool need_z);

// Exact conditional two-sided log10 p of homogeneity for two groups of one cell each
// (Zelen-type): conditional on each table's (k-1)-way margins and on u_0 + u_1 = 0 (u_g the
// shift of table g along s), P(u) ∝ w_0(u) w_1(-u), w_g(u) = prod_x 1 / (c^g_x - u s_x)!;
// p = sum of P(u) over P(u) <= P(0) (1 + 1e-7) (the §4.5 / §15.1 convention). 0 (p = 1) if
// either table is not informative under min_size.
double exact_log10_p_contrast2(const std::int64_t* c0, const std::int64_t* c1, int k,
                               std::int64_t min_size);

// M9c: exact conditional two-sided log10 p of homogeneity for any number of groups, with or
// without strata (executable definition: hgsse.reference.exact_log10_p_contrast_cells).
// Conditional on every informative cell's (k-1)-way margins and on sum_i u_i = 0, the group
// totals V_g = sum_{i in g} u_i have P(V) ∝ prod_g W_g(V_g) on sum_g V_g = 0 (W_g the
// convolution of the group's cell weights w_i(u) = prod_x 1 / (c_ix - u s_x)!); p = sum of
// P(V) over P(V) <= P(0) (1 + 1e-7). Groups without an informative cell drop out; fewer than
// two informative groups: 0 (p = 1). Two groups of one cell each: exactly
// exact_log10_p_contrast2.
// Computation: each cell's weights are kept where ln w_i >= max - T (T = D + Lambda + ln S + 40;
// D = sum_i (max ln w_i - ln w_i(0)), Lambda = sum_i ln(support size_i); the dropped mass is
// < e^-40 P(0)); groups are log-space convolutions of their cells; the denominator is the
// convolution of all groups at 0; the numerator sums the points with ln P(0) - Lambda_G - 40
// <= ln P(V) <= ln P(0) + ln(1 + 1e-7) (Lambda_G = sum_g ln(group support size); the skipped
// tail is < e^-40 P(0)): the first G' - 2 totals are enumerated with subtree bounds, and the
// last two form a log-concave slice whose interval above the threshold is found by binary
// search, so only its flanks are walked. The relative error of p is below 1e-15 plus
// rounding. `max_points` caps the work (weights evaluated + convolution products +
// enumerated points): beyond it the result is NaN with capped = true.
//
// M15 (two informative groups, with or without strata): when the predicted work of the M9c
// enumeration before its numerator walk (weights evaluated + convolution products; for two
// single cells the support size) exceeds `switch_work` (default, negative: `max_points`, so
// every table the enumeration finishes within its cap stays on it, bit-identical), or when the
// enumeration is capped in its numerator walk, the p is computed by tilted truncated
// linear-space windows of the two groups with an a-posteriori error bound (STATISTICS.md,
// "Two-group contrast exact p: tilted computation"); it is accepted when the bound on |ln p|
// is <= kExactTiltedMaxLnError, else the enumeration runs (and is capped as before). Three or
// more groups: the enumeration only.
struct ContrastExact {
  double log10_p = 0.0;
  bool capped = false;
  std::int64_t work = 0;  // weights + convolution products + enumerated points (enumeration)
  int method = 0;         // 0 fewer than two informative groups (p = 1), 1 enumeration, 2 tilted
  bool fallback = false;  // the tilted computation was tried and not certified
  double error_bound = 0.0;        // tilted: proven bound on |ln p - ln p_exact|
  double predicted_work = 0.0;     // two groups: predicted enumeration work (switch measure)
  int n_windows = 0;               // tilted: group windows convolved
};
enum class ContrastExactMethod { automatic, enumeration, tilted };
inline constexpr std::int64_t kDefaultContrastExactMaxPoints = 20'000'000;
ContrastExact exact_log10_p_contrast(const std::int64_t* cells, const SampleStrata& st, int k,
                                     std::int64_t max_points = kDefaultContrastExactMaxPoints,
                                     ContrastExactMethod method = ContrastExactMethod::automatic,
                                     double switch_work = -1.0);
// Process-wide counts of exact contrast p computations by method: trivial (p = 1),
// enumeration, tilted, fallback (tilted not certified), capped (M15).
void exact_contrast_counters(std::int64_t out[5]) noexcept;
void reset_exact_contrast_counters() noexcept;

}  // namespace hgsse
