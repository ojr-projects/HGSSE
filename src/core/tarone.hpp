// Full Tarone testability (M12; opt-in, CPU scan). docs/STATISTICS.md "Multiple testing"
// has the definitions and the validity argument; hgsse.reference.tarone_* is the
// executable definition.
//
// p_min of a candidate is the smallest exact conditional p-value attainable with its
// (k-1)-way margins (the engine's two-sided rule, tie tolerance 1e-7):
//   * unstratified: the support u in [ulo, uhi] has a log-concave law P(u), so p(u) is
//     smallest at the least likely point, an endpoint; p_min = the engine's exact p of that
//     extreme table;
//   * strata: T = sum_h u_h has the convolution of the per-stratum log-concave laws
//     (log-concave again), its endpoints are reached only by every stratum at its own
//     endpoint, so P(T_lo) = prod_h P_h(lo_h) (likewise T_hi) and
//     p_min >= min(P(T_lo), P(T_hi)) (+ the other endpoint when it ties within 1e-7).
//
// The scan bins a LOWER BOUND of log10 p_min per testable candidate into a fixed histogram
// (bin 0: "certainly testable or below 1e-50", counted at every threshold; bin b >= 1:
// lower edge kTaroneLo + (b - 1) * kTaroneBinWidth). Counting a candidate at every
// threshold at or above its bin's lower edge over-counts the testable set at every level,
// so the Tarone denominator solved on the histogram is a valid (conservative) one.
#pragma once

#include <cstdint>
#include <vector>

namespace hgsse {

inline constexpr double kTaroneLo = -50.0;        // lower edge of bin 1 (log10 units)
inline constexpr double kTaroneBinWidth = 0.01;   // decades
inline constexpr int kTaroneInner = 5000;         // bins 1..5000 cover [-50, 0)
inline constexpr int kTaroneBins = kTaroneInner + 1;
// Subtracted (decades) from every value before binning: covers the floating-point
// difference between this file's evaluation and the annotation's exact p (≈1e-12 relative).
inline constexpr double kTaroneMargin = 1e-6;
// Supports up to this many points are enumerated exactly (exact p_min / exact Z_h).
inline constexpr std::int64_t kTaroneEnumMax = std::int64_t{1} << 20;

// Bin of a lower bound v on log10 p_min (after the margin): 0 for v < kTaroneLo or -inf,
// else 1 + floor((v - kTaroneLo) / width) clamped to kTaroneBins - 1.
int tarone_bin(double log10_lower_bound) noexcept;

// ln(n!) for n in [0, size) from a table of lgamma(n + 1) (the same values the exact
// p-value functions compute with lgamma), lgamma beyond.
class LnFact {
 public:
  LnFact() = default;
  explicit LnFact(std::int64_t max_n);  // table for n <= max_n
  double operator()(std::int64_t n) const noexcept;
  const double* data() const noexcept { return v_.data(); }
  std::int64_t size() const noexcept { return static_cast<std::int64_t>(v_.size()); }

 private:
  std::vector<double> v_;
};

enum class TaroneKind : int { certain = 0, exact = 1, bound = 2 };

struct TaroneValue {
  TaroneKind kind = TaroneKind::exact;
  double log10_p = 0.0;  // exact log10 p_min, or a lower bound; -inf for `certain`
};

// Per-thread evaluator (scratch buffers). ln_cut: natural log of the "certainly testable"
// level (alpha / total candidates); -inf disables the shortcut (exact or bounded values
// for every table). lf must outlive the evaluator.
class TaroneEval {
 public:
  TaroneEval(const LnFact* lf, double ln_cut) : lf_(lf), ln_cut_(ln_cut) {}
  // One identifiable table (support >= 2 points).
  TaroneValue table(const std::int64_t* cells, int k);
  // Per-stratum tables [n_strata][2^k]; strata are informative as in the stratified test
  // (size >= max(1, min_stratum_size) and identifiable); at least one must be.
  TaroneValue strata(const std::int64_t* cells, int n_strata, int k, std::int64_t min_size);

 private:
  double f(const std::int64_t* cells, int k, std::int64_t u) const noexcept;
  std::int64_t mode(const std::int64_t* cells, int k, std::int64_t lo, std::int64_t hi) const;
  double ln_z_upper(const std::int64_t* cells, int k, std::int64_t lo, std::int64_t hi,
                    bool& exact);
  const LnFact* lf_;
  double ln_cut_;
  std::vector<double> lp_;
  std::vector<int> idx_;
};

// Exact log10 p_min of one table (any support; 0 for a one-point support) and of a
// stratified candidate (one informative stratum: the table's; none: 0). For annotation.
double log10_p_min(const std::int64_t* cells, int k);
double log10_p_min_stratified(const std::int64_t* cells, int n_strata, int k,
                              std::int64_t min_size);

// Tarone denominator from a histogram (kTaroneBins counts): j = min{j >= 1 :
// count(log10(alpha) - log10(j)) <= j}, count(t) = candidates whose bin's lower edge is
// <= t (bin 0 always). family = count at the final threshold (<= j).
struct TaroneSolve {
  std::int64_t j = 1;
  std::int64_t family = 0;
};
TaroneSolve tarone_solve(const std::int64_t* hist, int n_bins, double alpha);

}  // namespace hgsse
