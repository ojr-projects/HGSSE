#include "core/tarone.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <math.h>  // lgamma_r

namespace hgsse {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

inline int sgn(int x, int k) noexcept {
  return ((k - std::popcount(static_cast<unsigned>(x))) & 1) ? -1 : 1;
}

inline void interval(const std::int64_t* cells, int k, std::int64_t& lo, std::int64_t& hi) noexcept {
  std::int64_t mn = std::numeric_limits<std::int64_t>::max(), mp = mn;
  for (int x = 0; x < (1 << k); ++x) {
    if (sgn(x, k) < 0) mn = std::min(mn, cells[x]);
    else mp = std::min(mp, cells[x]);
  }
  lo = -mn;
  hi = mp;
}

// As the stratified test (strata.cpp `informative`): size >= max(1, min_size), identifiable.
inline bool informative(const std::int64_t* cells, int k, std::int64_t min_size) noexcept {
  std::int64_t n = 0;
  for (int x = 0; x < (1 << k); ++x) n += cells[x];
  if (n <= 0 || n < min_size) return false;
  std::int64_t lo, hi;
  interval(cells, k, lo, hi);
  return !(lo == 0 && hi == 0);
}

inline double lgamma_safe(double x) {
  int sg;
  return ::lgamma_r(x, &sg);
}

// The engine's two-sided rule at the least likely support point (exact_log10_p with t_obs
// = argmin logP): the smallest p-value any table with these margins can have.
double pmin_from_logp(const std::vector<double>& logP) {
  double mn = kInf, mx = -kInf;
  for (double v : logP) {
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const double thr = mn + std::log1p(1e-7);
  double max_sel = -kInf;
  for (double v : logP)
    if (v <= thr) max_sel = std::max(max_sel, v);
  double s_all = 0.0, s_sel = 0.0;
  for (double v : logP) {
    s_all += std::exp(v - mx);
    if (v <= thr) s_sel += std::exp(v - max_sel);
  }
  const double lse_all = mx + std::log(s_all);
  const double lse_sel = max_sel + std::log(s_sel);
  return std::min(0.0, (lse_sel - lse_all) / std::log(10.0));
}

}  // namespace

int tarone_bin(double v) noexcept {
  if (!(v > -kInf)) return 0;  // -inf (certainly testable) or NaN: counted everywhere
  const double x = (v - kTaroneMargin - kTaroneLo) / kTaroneBinWidth;
  if (!(x >= 0.0)) return 0;
  const double fl = std::floor(x);
  if (fl >= static_cast<double>(kTaroneInner)) return kTaroneBins - 1;
  return 1 + static_cast<int>(fl);
}

LnFact::LnFact(std::int64_t max_n) {
  if (max_n < 0) max_n = 0;
  v_.resize(static_cast<std::size_t>(max_n) + 1);
  for (std::int64_t n = 0; n <= max_n; ++n)
    v_[static_cast<std::size_t>(n)] = lgamma_safe(static_cast<double>(n) + 1.0);
}

double LnFact::operator()(std::int64_t n) const noexcept {
  if (n >= 0 && n < static_cast<std::int64_t>(v_.size())) return v_[static_cast<std::size_t>(n)];
  return lgamma_safe(static_cast<double>(n) + 1.0);
}

double TaroneEval::f(const std::int64_t* cells, int k, std::int64_t u) const noexcept {
  double v = 0.0;
  for (int x = 0; x < (1 << k); ++x) v -= (*lf_)(cells[x] - u * sgn(x, k));
  return v;
}

// argmax of the concave f on [lo, hi]: first u with f(u + 1) <= f(u).
std::int64_t TaroneEval::mode(const std::int64_t* cells, int k, std::int64_t lo,
                              std::int64_t hi) const {
  while (lo < hi) {
    const std::int64_t mid = lo + (hi - lo) / 2;
    if (f(cells, k, mid + 1) > f(cells, k, mid)) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

// Upper bound on ln Z = ln sum_u exp f(u) (exact when the support is enumerated).
double TaroneEval::ln_z_upper(const std::int64_t* cells, int k, std::int64_t lo,
                              std::int64_t hi, bool& exact) {
  const std::int64_t n = hi - lo + 1;
  if (n <= kTaroneEnumMax) {
    lp_.resize(static_cast<std::size_t>(n));
    double mx = -kInf;
    for (std::int64_t i = 0; i < n; ++i) {
      lp_[static_cast<std::size_t>(i)] = f(cells, k, lo + i);
      mx = std::max(mx, lp_[static_cast<std::size_t>(i)]);
    }
    double s = 0.0;
    for (double v : lp_) s += std::exp(v - mx);
    exact = true;
    return mx + std::log(s);
  }
  const std::int64_t m = mode(cells, k, lo, hi);
  double fm = f(cells, k, m);
  if (m > lo) fm = std::max(fm, f(cells, k, m - 1));
  if (m < hi) fm = std::max(fm, f(cells, k, m + 1));
  exact = false;
  return fm + std::log(static_cast<double>(n)) + 1e-9 * std::fabs(fm);
}

TaroneValue TaroneEval::table(const std::int64_t* cells, int k) {
  std::int64_t lo, hi;
  interval(cells, k, lo, hi);
  const std::int64_t n = hi - lo + 1;
  if (n <= 1) return TaroneValue{TaroneKind::exact, 0.0};
  const double tie = std::log1p(1e-7);
  const double lnn = std::log(static_cast<double>(n));
  double fm = -kInf;
  if (ln_cut_ > -kInf) {
    // p_min <= n (1 + 1e-7) P(e) / Z and Z >= exp(f) at any support point.
    const double flo = f(cells, k, lo), fhi = f(cells, k, hi), f0 = f(cells, k, 0);
    const double fe = std::min(flo, fhi);
    if (lnn + fe + tie - std::max({flo, fhi, f0}) <= ln_cut_)
      return TaroneValue{TaroneKind::certain, -kInf};
    if (n > 64) {
      fm = f(cells, k, mode(cells, k, lo, hi));
      if (lnn + fe + tie - fm <= ln_cut_) return TaroneValue{TaroneKind::certain, -kInf};
    }
  }
  if (n > kTaroneEnumMax) {
    // p_min >= P(e) / Z >= exp(f_e) / (n exp(f_mode)).
    bool ex = false;
    const double lnz = ln_z_upper(cells, k, lo, hi, ex);
    const double fe = std::min(f(cells, k, lo), f(cells, k, hi));
    return TaroneValue{TaroneKind::bound, std::min(0.0, (fe - lnz) / std::log(10.0))};
  }
  lp_.resize(static_cast<std::size_t>(n));
  for (std::int64_t i = 0; i < n; ++i) lp_[static_cast<std::size_t>(i)] = f(cells, k, lo + i);
  return TaroneValue{TaroneKind::exact, pmin_from_logp(lp_)};
}

TaroneValue TaroneEval::strata(const std::int64_t* cells, int n_strata, int k,
                               std::int64_t min_size) {
  idx_.clear();
  for (int h = 0; h < n_strata; ++h)
    if (informative(cells + (static_cast<std::size_t>(h) << k), k, min_size)) idx_.push_back(h);
  if (idx_.empty()) return TaroneValue{TaroneKind::exact, 0.0};
  if (idx_.size() == 1) return table(cells + (static_cast<std::size_t>(idx_[0]) << k), k);
  const double tie = std::log1p(1e-7);
  double FL = 0.0, FH = 0.0, Kmax = 0.0;
  std::int64_t NT = 1;
  for (int h : idx_) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    std::int64_t lo, hi;
    interval(row, k, lo, hi);
    const double flo = f(row, k, lo), fhi = f(row, k, hi);
    FL += flo;
    FH += fhi;
    NT += hi - lo;
    if (ln_cut_ > -kInf) Kmax += std::max({flo, fhi, f(row, k, 0)});
  }
  const double fe = std::min(FL, FH), fo = std::max(FL, FH);
  if (ln_cut_ > -kInf &&
      std::log(static_cast<double>(NT)) + fe + tie - Kmax <= ln_cut_)
    return TaroneValue{TaroneKind::certain, -kInf};
  bool all_exact = true;
  double lnz = 0.0;
  for (int h : idx_) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    std::int64_t lo, hi;
    interval(row, k, lo, hi);
    bool ex = false;
    lnz += ln_z_upper(row, k, lo, hi, ex);
    all_exact = all_exact && ex;
  }
  // P(T_e) (+ P(T_o) when it ties with it within the engine's tolerance) <= p_min.
  double lnl = (fo - fe <= tie) ? fe + std::log1p(std::exp(fo - fe)) : fe;
  lnl -= lnz;
  return TaroneValue{all_exact ? TaroneKind::exact : TaroneKind::bound,
                     std::min(0.0, lnl / std::log(10.0))};
}

double log10_p_min(const std::int64_t* cells, int k) {
  std::int64_t lo, hi;
  interval(cells, k, lo, hi);
  if (lo > 0 || hi < 0) throw std::invalid_argument("table has negative cells");
  if (hi - lo >= (std::int64_t{1} << 32))
    throw std::invalid_argument("exact p-value support too large (> 2^32 tables)");
  if (hi == lo) return 0.0;
  const LnFact none;
  std::vector<double> lp(static_cast<std::size_t>(hi - lo) + 1);
  for (std::int64_t u = lo; u <= hi; ++u) {
    double v = 0.0;
    for (int x = 0; x < (1 << k); ++x) v -= none(cells[x] - u * sgn(x, k));
    lp[static_cast<std::size_t>(u - lo)] = v;
  }
  return pmin_from_logp(lp);
}

double log10_p_min_stratified(const std::int64_t* cells, int n_strata, int k,
                              std::int64_t min_size) {
  const LnFact none;
  TaroneEval ev(&none, -kInf);
  return ev.strata(cells, n_strata, k, min_size).log10_p;
}

TaroneSolve tarone_solve(const std::int64_t* hist, int n_bins, double alpha) {
  if (!(alpha > 0.0 && alpha < 1.0)) throw std::invalid_argument("alpha must be in (0, 1)");
  if (n_bins != kTaroneBins) throw std::invalid_argument("Tarone histogram has the wrong size");
  std::vector<std::int64_t> cum(static_cast<std::size_t>(n_bins));
  std::int64_t total = 0;
  for (int b = 0; b < n_bins; ++b) {
    if (hist[b] < 0) throw std::invalid_argument("negative Tarone histogram count");
    total += hist[b];
    cum[static_cast<std::size_t>(b)] = total;
  }
  const double la = std::log10(alpha);
  // Candidates whose bin's lower edge is <= t (bin 0 always); 1e-9 over-includes (safe).
  auto count = [&](std::int64_t j) {
    const double t = la - std::log10(static_cast<double>(j));
    const double x = (t - kTaroneLo) / kTaroneBinWidth + 1e-9;
    int bmax = 0;
    if (x >= 0.0) bmax = static_cast<int>(std::min<double>(n_bins - 1, 1.0 + std::floor(x)));
    return cum[static_cast<std::size_t>(bmax)];
  };
  std::int64_t lo = 1, hi = std::max<std::int64_t>(1, total);
  while (lo < hi) {
    const std::int64_t mid = lo + (hi - lo) / 2;
    if (count(mid) <= mid) hi = mid;
    else lo = mid + 1;
  }
  return TaroneSolve{lo, count(lo)};
}

}  // namespace hgsse
