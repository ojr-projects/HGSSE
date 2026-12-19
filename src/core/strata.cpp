#include "core/strata.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <math.h>  // lgamma_r

#include "core/counts.hpp"
#include "core/stats.hpp"

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace hgsse {

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

inline int sign_g2(int x, int k) noexcept {
  return ((k - std::popcount(static_cast<unsigned>(x))) & 1) ? -1 : 1;
}

inline double lgamma_safe(double x) {
  int sg;
  return ::lgamma_r(x, &sg);
}

// Interval (lo, hi) of a table (§4.2): lo = -min_{s=-1} c, hi = min_{s=+1} c.
inline void interval(const std::int64_t* cells, int k, std::int64_t& lo, std::int64_t& hi) noexcept {
  std::int64_t mn = std::numeric_limits<std::int64_t>::max(), mp = mn;
  for (int x = 0; x < (1 << k); ++x) {
    if (sign_g2(x, k) < 0) mn = std::min(mn, cells[x]);
    else mp = std::min(mp, cells[x]);
  }
  lo = -mn;
  hi = mp;
}

// Informative: size >= max(1, min_size) and identifiable.
inline bool informative(const std::int64_t* cells, int k, std::int64_t min_size) noexcept {
  std::int64_t n = 0;
  for (int x = 0; x < (1 << k); ++x) n += cells[x];
  if (n <= 0 || n < min_size) return false;
  std::int64_t lo, hi;
  interval(cells, k, lo, hi);
  return !(lo == 0 && hi == 0);
}

// Root of f(d) = sum s ln(c - d s) = theta on (lo, hi): bracketed Newton with bisection
// fallback (reference._solve_delta_target). inv_out = sum_x 1 / m_x at the root.
double solve_target(const double* c, const double* s, int size, double lo, double hi,
                    double theta, bool has_guess, double guess) {
  const double width = hi - lo;
  const double tol = 1e-12 * width;
  double a = lo, b = hi;
  double d;
  if (has_guess && lo < guess && guess < hi) d = guess;
  else d = (lo < 0.0 && 0.0 < hi) ? 0.0 : 0.5 * (lo + hi);
  double m[64], lm[64];
  for (int it = 0; it < 200; ++it) {
    for (int x = 0; x < size; ++x) m[x] = c[x] - d * s[x];
    log_n(m, lm, size);
    double f = 0.0, fp = 0.0;
    for (int x = 0; x < size; ++x) {
      f += s[x] * lm[x];
      fp -= 1.0 / m[x];
    }
    f -= theta;
    if (f == 0.0) return d;
    if (f > 0.0) a = d;
    else b = d;
    double step = f / fp;
    double d_new = d - step;
    if (!(a < d_new && d_new < b)) {
      d_new = 0.5 * (a + b);
      step = d - d_new;
    }
    if (std::fabs(step) <= tol || (b - a) <= tol) return d_new;
    d = d_new;
  }
  return d;
}

inline double inv_sum(const double* c, const double* s, int size, double d) noexcept {
  double v = 0.0;
  for (int x = 0; x < size; ++x) v += 1.0 / (c[x] - d * s[x]);
  return v;
}

// 2 D(a || b) = 2 sum [a ln(a/b) - a + b]; cells with a = 0 contribute b.
double dev2(const double* a, const double* b, int size) {
  double ratio[64], lr[64];
  for (int x = 0; x < size; ++x) ratio[x] = a[x] > 0.0 ? a[x] / b[x] : 1.0;
  log_n(ratio, lr, size);
  double sum = 0.0;
  for (int x = 0; x < size; ++x) {
    if (a[x] > 0.0) sum += a[x] * lr[x] - a[x] + b[x];
    else sum += b[x];
  }
  return 2.0 * sum;
}

// ln Q(a, x), regularised upper incomplete gamma (reference._log_gammaincc).
double log_gammaincc(double a, double x) {
  if (x <= 0.0) return 0.0;
  const double lpre = -x + a * std::log(x) - lgamma_safe(a);
  if (x < a + 1.0) {
    double ap = a, term = 1.0 / a, ssum = 1.0 / a;
    for (int i = 0; i < 10000; ++i) {
      ap += 1.0;
      term *= x / ap;
      ssum += term;
      if (std::fabs(term) < std::fabs(ssum) * 1e-17) break;
    }
    const double P = std::exp(lpre + std::log(ssum));
    return P < 1.0 ? std::log1p(-P) : -kInf;
  }
  const double tiny = 1e-300;
  double b = x + 1.0 - a, c = 1.0 / tiny, d = 1.0 / b, h = d;
  for (int i = 1; i < 10000; ++i) {
    const double an = -i * (i - a);
    b += 2.0;
    d = an * d + b;
    if (std::fabs(d) < tiny) d = tiny;
    c = b + an / c;
    if (std::fabs(c) < tiny) c = tiny;
    d = 1.0 / d;
    const double de = d * c;
    h *= de;
    if (std::fabs(de - 1.0) < 1e-16) break;
  }
  return lpre + std::log(h);
}

}  // namespace

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------
void validate_strata(const BitMatrix& bits, const SampleStrata& st) {
  const int S = st.n_strata();
  if (S < 1 || S > kMaxSampleStrata)
    throw std::invalid_argument("number of sample strata must be in [1, 1024]");
  if (st.word_off.size() != st.size.size() || st.n_words.size() != st.size.size())
    throw std::invalid_argument("strata layout vectors must have equal lengths");
  if (st.min_stratum_size < 0) throw std::invalid_argument("min_stratum_size must be >= 0");
  std::int64_t end = 0;
  for (int h = 0; h < S; ++h) {
    const std::int64_t n = st.size[h], nw = st.n_words[h], off = st.word_off[h];
    if (n < 0 || nw != (n + 63) / 64) throw std::invalid_argument("n_words must be ceil(size / 64)");
    if (off < end) throw std::invalid_argument("stratum word ranges must be ascending and disjoint");
    end = off + nw;
  }
  if (end > static_cast<std::int64_t>(bits.used_words()))
    throw std::invalid_argument("stratum word ranges exceed the bit matrix");
  if (st.has_groups()) {  // M9 contrast cells
    if (st.group.size() != st.size.size())
      throw std::invalid_argument("contrast groups must have one entry per stratum");
    if (st.n_groups < 2 || st.n_groups > kMaxSampleStrata)
      throw std::invalid_argument("a contrast needs 2..1024 groups");
    for (const std::int32_t g : st.group)
      if (g < -1 || g >= st.n_groups) throw std::invalid_argument("contrast group out of range");
  }
  for (std::size_t j = 0; j < bits.n_cols(); ++j) {
    const std::uint64_t* col = bits.col(j);
    for (int h = 0; h < S; ++h) {
      const std::int64_t tail = st.size[h] % 64;
      if (tail == 0) continue;
      const std::uint64_t mask = ~((std::uint64_t{1} << tail) - 1);
      if (col[st.word_off[h] + st.n_words[h] - 1] & mask)
        throw std::invalid_argument("stratum padding bits must be zero");
    }
  }
}

StratifiedBits stratify_bits(const BitMatrix& src, const std::int32_t* labels, int n_strata,
                             std::int64_t min_stratum_size, int n_threads) {
  if (n_strata < 1 || n_strata > kMaxSampleStrata)
    throw std::invalid_argument("number of sample strata must be in [1, 1024]");
  if (min_stratum_size < 0) throw std::invalid_argument("min_stratum_size must be >= 0");
  const std::size_t M = src.M();
  std::vector<std::int64_t> size(static_cast<std::size_t>(n_strata), 0);
  for (std::size_t m = 0; m < M; ++m) {
    const std::int32_t l = labels[m];
    if (l < 0 || l >= n_strata) throw std::invalid_argument("stratum label out of range");
    ++size[static_cast<std::size_t>(l)];
  }
  StratifiedBits out;
  SampleStrata& st = out.layout;
  st.size = size;
  st.min_stratum_size = min_stratum_size;
  st.word_off.resize(size.size());
  st.n_words.resize(size.size());
  std::int64_t words = 0;
  for (std::size_t h = 0; h < size.size(); ++h) {
    st.word_off[h] = words;
    st.n_words[h] = (size[h] + 63) / 64;
    words += st.n_words[h];
  }
  std::vector<std::int64_t> next(size.size());
  for (std::size_t h = 0; h < size.size(); ++h) next[h] = 64 * st.word_off[h];
  out.position.resize(M);
  for (std::size_t m = 0; m < M; ++m) out.position[m] = next[static_cast<std::size_t>(labels[m])]++;
  out.bits = BitMatrix(static_cast<std::size_t>(64 * words), src.n_cols());
  const std::int64_t n_cols = static_cast<std::int64_t>(src.n_cols());
  const std::size_t used = src.used_words();
  const std::int64_t* pos = out.position.data();
  BitMatrix& dst = out.bits;
  const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(static) num_threads(nt)
  for (std::int64_t j = 0; j < n_cols; ++j) {
    const std::uint64_t* s = src.col(static_cast<std::size_t>(j));
    std::uint64_t* d = dst.col(static_cast<std::size_t>(j));
    for (std::size_t w = 0; w < used; ++w) {
      std::uint64_t x = s[w];
      while (x) {
        const int b = std::countr_zero(x);
        const std::int64_t p = pos[w * 64 + static_cast<std::size_t>(b)];
        d[p >> 6] |= std::uint64_t{1} << (p & 63);
        x &= x - 1;
      }
    }
  }
  return out;
}

void cell_tables_stratified(const BitMatrix& bits, const SampleStrata& st,
                            const std::int64_t* cols, int k, std::int64_t* cells,
                            bool all_strata) {
  const int size = 1 << k;
  const std::uint64_t* ptrs[16];
  for (int h = 0; h < st.n_strata(); ++h) {
    std::int64_t* row = cells + static_cast<std::size_t>(h) * static_cast<std::size_t>(size);
    if (!all_strata && !st.active(h)) {
      for (int x = 0; x < size; ++x) row[x] = 0;
      continue;
    }
    for (int j = 0; j < k; ++j) ptrs[j] = bits.col(static_cast<std::size_t>(cols[j])) + st.word_off[h];
    and_monomials(ptrs, k, static_cast<std::size_t>(st.n_words[h]), st.size[h], row);
    mobius_superset(row, k);
  }
}

// ---------------------------------------------------------------------------
// Statistic
// ---------------------------------------------------------------------------
int StratSolver::n_informative(const std::int64_t* cells, int n_strata, int k,
                               std::int64_t min_stratum_size) noexcept {
  int n = 0;
  for (int h = 0; h < n_strata; ++h) n += informative(cells + (static_cast<std::size_t>(h) << k), k, min_stratum_size);
  return n;
}

int StratSolver::prepare(const std::int64_t* cells, int n_strata, int k,
                         std::int64_t min_stratum_size) {
  const int size = 1 << k;
  cells_ = cells;
  S_ = n_strata;
  k_ = k;
  g2_sum_ = 0.0;
  z_single_ = 0.0;
  idx_.clear();
  for (int h = 0; h < n_strata; ++h)
    if (informative(cells + (static_cast<std::size_t>(h) << k), k, min_stratum_size)) idx_.push_back(h);
  const int n_inf = static_cast<int>(idx_.size());
  if (n_inf == 0) return 0;
  double s[64];
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  c_.resize(static_cast<std::size_t>(n_inf) * size);
  lo_.resize(n_inf);
  hi_.resize(n_inf);
  d0_.resize(n_inf);
  g2h_.resize(n_inf);
  tobs_.resize(n_inf);
  guess_.resize(n_inf);
  double lc[64];
  for (int i = 0; i < n_inf; ++i) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(idx_[i]) << k);
    double* c = &c_[static_cast<std::size_t>(i) * size];
    for (int x = 0; x < size; ++x) c[x] = static_cast<double>(row[x]);
    std::int64_t lo, hi;
    interval(row, k, lo, hi);
    lo_[i] = static_cast<double>(lo);
    hi_[i] = static_cast<double>(hi);
    const G2Result g = g2(row, k);
    g2h_[i] = g.g2;
    d0_[i] = g.delta;
    z_single_ = g.z;
    if (lo == 0) {
      tobs_[i] = kInf;
    } else if (hi == 0) {
      tobs_[i] = -kInf;
    } else {
      log_n(c, lc, size);
      double t = 0.0;
      for (int x = 0; x < size; ++x) t += s[x] * lc[x];
      tobs_[i] = t;
    }
  }
  for (int i = 0; i < n_inf; ++i) g2_sum_ += g2h_[i];
  return n_inf;
}

double StratSolver::common_bound() const noexcept {
  const int n = static_cast<int>(idx_.size());
  if (n <= 1 || n > 64) return g2_sum_;
  auto F = [&](double th) {
    double v = 0.0;
    for (int i = 0; i < n; ++i) v += std::min(g2h_[i], 2.0 * d0_[i] * th);
    return v;
  };
  double best = 0.0;  // F(0)
  for (int i = 0; i < n; ++i)
    if (d0_[i] != 0.0) best = std::max(best, F(g2h_[i] / (2.0 * d0_[i])));
  return std::min(best, g2_sum_);
}

StratG2Result StratSolver::solve(const std::int64_t* cells, int n_strata, int k,
                                 std::int64_t min_stratum_size, StratDetail* detail) {
  prepare(cells, n_strata, k, min_stratum_size);
  return finish(detail);
}

StratG2Result StratSolver::finish(StratDetail* detail) {
  const int k = k_, n_strata = S_;
  const int size = 1 << k;
  StratG2Result r;
  if (detail) {
    for (int h = 0; h < n_strata; ++h) {
      if (detail->g2) detail->g2[h] = 0.0;
      if (detail->delta_null) detail->delta_null[h] = 0.0;
      if (detail->delta_common) detail->delta_common[h] = 0.0;
      if (detail->theta_obs) detail->theta_obs[h] = std::nan("");
      if (detail->informative) detail->informative[h] = 0;
    }
  }
  const int n_inf = static_cast<int>(idx_.size());
  r.n_informative = n_inf;
  if (n_inf == 0) return r;
  double s[64];
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  const double g2_sum = g2_sum_;
  r.g2_sum = g2_sum;
  if (detail) {
    for (int i = 0; i < n_inf; ++i) {
      const int h = idx_[i];
      if (detail->g2) detail->g2[h] = g2h_[i];
      if (detail->delta_null) detail->delta_null[h] = d0_[i];
      if (detail->theta_obs) detail->theta_obs[h] = tobs_[i];
      if (detail->informative) detail->informative[h] = 1;
    }
  }
  if (n_inf == 1) {
    r.g2_common = g2h_[0];
    r.theta = tobs_[0];
    r.z = z_single_;
    r.theta_infinite = !std::isfinite(tobs_[0]);
    return r;
  }
  bool all_lo0 = true, all_hi0 = true;
  for (int i = 0; i < n_inf; ++i) {
    all_lo0 = all_lo0 && lo_[i] == 0.0;
    all_hi0 = all_hi0 && hi_[i] == 0.0;
  }
  if (all_lo0 || all_hi0) {
    r.theta = all_lo0 ? kInf : -kInf;
    r.theta_infinite = true;
    r.g2_common = g2_sum;
    r.z = std::copysign(std::sqrt(g2_sum), r.theta);
    return r;
  }

  double A = kInf, B = -kInf;
  for (int i = 0; i < n_inf; ++i) {
    A = std::min(A, tobs_[i]);
    B = std::max(B, tobs_[i]);
  }
  double theta;
  if (A == B) {
    theta = A;
  } else {
    double wsum = 0.0, wt = 0.0;
    bool any_fin = false;
    for (int i = 0; i < n_inf; ++i) {
      if (!std::isfinite(tobs_[i])) continue;
      const double* c = &c_[static_cast<std::size_t>(i) * size];
      double iv = 0.0;
      for (int x = 0; x < size; ++x) iv += 1.0 / c[x];
      const double w = 1.0 / iv;
      wsum += w;
      wt += w * tobs_[i];
      any_fin = true;
    }
    theta = any_fin ? wt / wsum : 0.0;
    if (std::isfinite(A) && std::isfinite(B)) theta = std::min(std::max(theta, A), B);
    if (!(A <= theta && theta <= B)) theta = std::isfinite(A) ? A : B;
    double a = A, b = B;
    for (int i = 0; i < n_inf; ++i) guess_[i] = d0_[i];
    double inv[kMaxSampleStrata];
    for (int it = 0; it < 200; ++it) {
      double Ssum = 0.0, Sp = 0.0;
      for (int i = 0; i < n_inf; ++i) {
        const double* c = &c_[static_cast<std::size_t>(i) * size];
        const double dh = solve_target(c, s, size, lo_[i], hi_[i], theta, true, guess_[i]);
        guess_[i] = dh;
        Ssum += dh;
        inv[i] = inv_sum(c, s, size, dh);
        Sp -= 1.0 / inv[i];
      }
      if (Ssum == 0.0) break;
      if (Ssum > 0.0) a = theta;
      else b = theta;
      double step = Ssum / Sp;
      double th_new = theta - step;
      if (!(a < th_new && th_new < b)) {
        if (std::isfinite(a) && std::isfinite(b)) th_new = 0.5 * (a + b);
        else if (std::isfinite(a)) th_new = a + std::max(1.0, std::fabs(a));
        else th_new = b - std::max(1.0, std::fabs(b));
        step = theta - th_new;
      }
      const double tol = 1e-12 * std::max(1.0, std::fabs(theta));
      if (std::fabs(step) <= tol || (b - a) <= tol) {
        theta = th_new;
        break;
      }
      for (int i = 0; i < n_inf; ++i) guess_[i] -= (th_new - theta) / inv[i];
      theta = th_new;
    }
  }
  double het = 0.0, com = 0.0;
  double m1[64], m0[64];
  for (int i = 0; i < n_inf; ++i) {
    const double* c = &c_[static_cast<std::size_t>(i) * size];
    const double dh = (A == B) ? 0.0 : solve_target(c, s, size, lo_[i], hi_[i], theta, false, 0.0);
    if (detail && detail->delta_common) detail->delta_common[idx_[i]] = dh;
    for (int x = 0; x < size; ++x) {
      m1[x] = c[x] - dh * s[x];
      m0[x] = c[x] - d0_[i] * s[x];
    }
    het += dev2(c, m1, size);
    com += dev2(m1, m0, size);
  }
  r.theta = theta;
  r.g2_het = std::max(0.0, het);
  r.g2_common = std::max(0.0, com);
  r.z = theta != 0.0 ? std::copysign(std::sqrt(r.g2_common), theta) : 0.0;
  return r;
}

StratG2Result g2_stratified(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size, StratDetail* detail) {
  StratSolver solver;
  return solver.solve(cells, n_strata, k, min_stratum_size, detail);
}

double g2_stratified_upper_bound(const std::int64_t* cells, int n_strata, int k,
                                 std::int64_t min_stratum_size, bool refined) noexcept {
  double U = 0.0;
  for (int h = 0; h < n_strata; ++h) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    if (!informative(row, k, min_stratum_size)) continue;
    U += refined ? g2_upper_bound_refined(row, k) : g2_upper_bound(row, k);
  }
  return U;
}

// ---------------------------------------------------------------------------
// p-values
// ---------------------------------------------------------------------------
// The M6 computation (log-space pairwise convolution of the full supports), unchanged: the
// convolution method of exact_stratified (M11).
static double exact_log10_p_stratified_conv(const std::int64_t* cells, int n_strata, int k,
                                            std::int64_t min_stratum_size) {
  const int size = 1 << k;
  std::vector<int> idx;
  for (int h = 0; h < n_strata; ++h)
    if (informative(cells + (static_cast<std::size_t>(h) << k), k, min_stratum_size)) idx.push_back(h);
  if (idx.empty()) return 0.0;
  if (idx.size() == 1) return exact_log10_p(cells + (static_cast<std::size_t>(idx[0]) << k), k);
  int s[64];
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  std::vector<double> dist, lp, tmp;
  std::int64_t tlo = 0;
  for (int h : idx) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    std::int64_t lo, hi;
    interval(row, k, lo, hi);
    if (hi - lo >= (std::int64_t{1} << 31))
      throw std::invalid_argument("exact p-value support too large");
    const std::size_t n = static_cast<std::size_t>(hi - lo) + 1;
    lp.assign(n, 0.0);
    double mx = -kInf;
    for (std::size_t i = 0; i < n; ++i) {
      const std::int64_t u = lo + static_cast<std::int64_t>(i);
      double v = 0.0;
      for (int x = 0; x < size; ++x) v -= lgamma_safe(static_cast<double>(row[x] - u * s[x]) + 1.0);
      lp[i] = v;
      mx = std::max(mx, v);
    }
    for (double& v : lp) v -= mx;
    tlo += lo;
    if (dist.empty()) {
      dist = lp;
      continue;
    }
    const std::size_t na = dist.size(), nb = lp.size();
    tmp.assign(na + nb - 1, -kInf);
    for (std::size_t t = 0; t < na + nb - 1; ++t) {
      const std::size_t i0 = t + 1 > nb ? t + 1 - nb : 0, i1 = std::min(t, na - 1);
      double m = -kInf;
      for (std::size_t i = i0; i <= i1; ++i) m = std::max(m, dist[i] + lp[t - i]);
      double sum = 0.0;
      for (std::size_t i = i0; i <= i1; ++i) sum += std::exp(dist[i] + lp[t - i] - m);
      tmp[t] = m + std::log(sum);
    }
    dist.swap(tmp);
  }
  const double lp0 = dist[static_cast<std::size_t>(-tlo)];
  const double thr = lp0 + std::log1p(1e-7);
  double mx = -kInf, max_sel = -kInf;
  for (double v : dist) {
    mx = std::max(mx, v);
    if (v <= thr) max_sel = std::max(max_sel, v);
  }
  double s_all = 0.0, s_sel = 0.0;
  for (double v : dist) {
    s_all += std::exp(v - mx);
    if (v <= thr) s_sel += std::exp(v - max_sel);
  }
  const double lse_all = mx + std::log(s_all);
  const double lse_sel = max_sel + std::log(s_sel);
  return std::min(0.0, (lse_sel - lse_all) / std::log(10.0));
}

double chi2_log10_sf(double x, int df) {
  if (df <= 0) return 0.0;
  if (df == 1) return asymptotic_log10_p(x);
  const double xx = std::max(0.0, x);
  return std::min(0.0, log_gammaincc(0.5 * df, 0.5 * xx) / std::log(10.0));
}

StratScore strata_score(const StratG2Result& r, StrataScore rule) noexcept {
  StratScore out;
  out.hist_value = r.z;
  out.n_informative = r.n_informative;
  if (rule == StrataScore::common) {
    out.score = r.g2_common;
  } else if (r.n_informative > 0) {
    const double lp = chi2_log10_sf(r.g2_sum, r.n_informative);
    out.score = lp < 0.0 ? -lp : 0.0;
  }
  return out;
}

StratScore score_columns_strata(const BitMatrix& bits, const SampleStrata& st,
                                const std::int64_t* cols, int k, StrataScore rule,
                                std::int64_t* cells, StratSolver& solver) {
  cell_tables_stratified(bits, st, cols, k, cells, false);
  return strata_score(solver.solve(cells, st.n_strata(), k, st.min_stratum_size), rule);
}

// ---------------------------------------------------------------------------
// M9 group contrast
// ---------------------------------------------------------------------------
int ContrastSolver::n_groups_informative(const std::int64_t* cells, const SampleStrata& st,
                                         int k) noexcept {
  const int G = st.n_groups;
  std::uint64_t seen_small = 0;  // groups < 64
  std::vector<std::uint8_t> seen_big;
  int n = 0;
  for (int h = 0; h < st.n_strata(); ++h) {
    const int g = st.group[static_cast<std::size_t>(h)];
    if (g < 0) continue;
    if (g < 64 ? ((seen_small >> g) & 1u) : (!seen_big.empty() && seen_big[static_cast<std::size_t>(g)]))
      continue;
    if (!informative(cells + (static_cast<std::size_t>(h) << k), k, st.min_stratum_size)) continue;
    if (g < 64) {
      seen_small |= std::uint64_t{1} << g;
    } else {
      if (seen_big.empty()) seen_big.assign(static_cast<std::size_t>(G), 0);
      seen_big[static_cast<std::size_t>(g)] = 1;
    }
    ++n;
  }
  return n;
}

int ContrastSolver::prepare(const std::int64_t* cells, const SampleStrata& st, int k) {
  const int G = st.n_groups;
  const std::size_t size = std::size_t{1} << k;
  st_ = &st;
  k_ = k;
  off_.assign(static_cast<std::size_t>(G) + 1, 0);
  cnt_.assign(static_cast<std::size_t>(G), 0);
  ninf_.assign(static_cast<std::size_t>(G), 0);
  int total = 0;
  for (int h = 0; h < st.n_strata(); ++h) {
    const int g = st.group[static_cast<std::size_t>(h)];
    if (g >= 0) {
      ++cnt_[static_cast<std::size_t>(g)];
      ++total;
    }
  }
  for (int g = 0; g < G; ++g) off_[static_cast<std::size_t>(g) + 1] = off_[static_cast<std::size_t>(g)] + cnt_[static_cast<std::size_t>(g)];
  buf_.resize(static_cast<std::size_t>(total) * size);
  std::vector<int>& pos = ninf_;  // reused as a write cursor, then recomputed below
  for (int g = 0; g < G; ++g) pos[static_cast<std::size_t>(g)] = off_[static_cast<std::size_t>(g)];
  for (int h = 0; h < st.n_strata(); ++h) {
    const int g = st.group[static_cast<std::size_t>(h)];
    if (g < 0) continue;
    const std::int64_t* src = cells + (static_cast<std::size_t>(h) << k);
    std::copy(src, src + size, buf_.data() + static_cast<std::size_t>(pos[static_cast<std::size_t>(g)]++) * size);
  }
  ng_inf_ = 0;
  for (int g = 0; g < G; ++g) {
    const int n = StratSolver::n_informative(buf_.data() + static_cast<std::size_t>(off_[static_cast<std::size_t>(g)]) * size,
                                             cnt_[static_cast<std::size_t>(g)], k, st.min_stratum_size);
    ninf_[static_cast<std::size_t>(g)] = n;
    ng_inf_ += n > 0;
  }
  all_.prepare(buf_.data(), total, k, st.min_stratum_size);
  return ng_inf_;
}

ContrastResult ContrastSolver::finish(ContrastDetail* detail, bool need_thetas) {
  const SampleStrata& st = *st_;
  const int G = st.n_groups, k = k_;
  const std::size_t size = std::size_t{1} << k;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  ContrastResult r;
  r.n_groups_informative = ng_inf_;
  if (detail) {
    for (int g = 0; g < G; ++g) {
      if (detail->theta) detail->theta[g] = nan;
      if (detail->g2) detail->g2[g] = 0.0;
      if (detail->n_informative) detail->n_informative[g] = ninf_[static_cast<std::size_t>(g)];
      if (detail->table) {
        std::int64_t* t = detail->table + static_cast<std::size_t>(g) * size;
        std::fill(t, t + size, std::int64_t{0});
        for (int i = off_[static_cast<std::size_t>(g)]; i < off_[static_cast<std::size_t>(g) + 1]; ++i) {
          const std::int64_t* row = buf_.data() + static_cast<std::size_t>(i) * size;
          for (std::size_t x = 0; x < size; ++x) t[x] += row[x];
        }
      }
    }
  }
  const bool thetas = need_thetas || detail != nullptr;
  // Per-group fits: needed for the score when a group has >= 2 informative cells (its own
  // heterogeneity), for theta_g / g2_g otherwise.
  double het_groups = 0.0;
  double th[2] = {nan, nan};
  for (int g = 0; g < G; ++g) {
    const int n = ninf_[static_cast<std::size_t>(g)];
    if (n == 0 || (n == 1 && !thetas)) continue;
    const StratG2Result rg =
        grp_.solve(buf_.data() + static_cast<std::size_t>(off_[static_cast<std::size_t>(g)]) * size,
                   cnt_[static_cast<std::size_t>(g)], k, st.min_stratum_size);
    het_groups += rg.g2_het;
    if (g < 2) th[g] = rg.theta;
    if (detail) {
      if (detail->theta) detail->theta[g] = rg.theta;
      if (detail->g2) detail->g2[g] = rg.g2_common;
    }
  }
  const StratG2Result ra = all_.finish();
  r.n_cells_informative = ra.n_informative;
  r.g2_sum = ra.g2_sum;
  r.g2_common = ra.g2_common;
  r.theta_common = ra.theta;
  r.g2_het = ra.g2_het;
  if (ng_inf_ < 2) return r;
  r.df = ng_inf_ - 1;
  r.g2_contrast = std::max(0.0, ra.g2_het - het_groups);
  if (G == 2 && thetas) {
    r.theta_diff = th[1] - th[0];
    const double sg = r.theta_diff > 0.0 ? 1.0 : (r.theta_diff < 0.0 ? -1.0 : 0.0);
    r.z = sg * std::sqrt(r.g2_contrast);
  } else {
    r.z = std::sqrt(r.g2_contrast);
  }
  return r;
}

ContrastResult ContrastSolver::solve(const std::int64_t* cells, const SampleStrata& st, int k,
                                     ContrastDetail* detail, bool need_thetas) {
  prepare(cells, st, k);
  return finish(detail, need_thetas);
}

StratScore contrast_score(const ContrastResult& r) noexcept {
  StratScore out;
  out.score = r.g2_contrast;
  out.hist_value = r.z;
  out.n_informative = r.n_groups_informative;
  return out;
}

StratScore score_columns_contrast(const BitMatrix& bits, const SampleStrata& st,
                                  const std::int64_t* cols, int k, std::int64_t* cells,
                                  ContrastSolver& solver, bool need_z) {
  cell_tables_stratified(bits, st, cols, k, cells, false);
  return contrast_score(solver.solve(cells, st, k, nullptr, need_z));
}

double exact_log10_p_contrast2(const std::int64_t* c0, const std::int64_t* c1, int k,
                               std::int64_t min_size) {
  if (!informative(c0, k, min_size) || !informative(c1, k, min_size)) return 0.0;
  const int size = 1 << k;
  int s[64];
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  std::int64_t lo0, hi0, lo1, hi1;
  interval(c0, k, lo0, hi0);
  interval(c1, k, lo1, hi1);
  // u = u_0 = -u_1: c0 - u s >= 0 and c1 + u s >= 0.
  const std::int64_t lo = std::max(lo0, -hi1), hi = std::min(hi0, -lo1);
  if (hi - lo >= (std::int64_t{1} << 31)) throw std::invalid_argument("exact p-value support too large");
  const std::size_t n = static_cast<std::size_t>(hi - lo) + 1;
  std::vector<double> lp(n);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int64_t u = lo + static_cast<std::int64_t>(i);
    double v = 0.0;
    for (int x = 0; x < size; ++x) {
      v -= lgamma_safe(static_cast<double>(c0[x] - u * s[x]) + 1.0);
      v -= lgamma_safe(static_cast<double>(c1[x] + u * s[x]) + 1.0);
    }
    lp[i] = v;
  }
  const double lp0 = lp[static_cast<std::size_t>(-lo)];
  const double thr = lp0 + std::log1p(1e-7);
  double mx = -kInf, max_sel = -kInf;
  for (double v : lp) {
    mx = std::max(mx, v);
    if (v <= thr) max_sel = std::max(max_sel, v);
  }
  double s_all = 0.0, s_sel = 0.0;
  for (double v : lp) {
    s_all += std::exp(v - mx);
    if (v <= thr) s_sel += std::exp(v - max_sel);
  }
  return std::min(0.0, (max_sel + std::log(s_sel) - mx - std::log(s_all)) / std::log(10.0));
}

namespace {

// Truncated log weights of one informative cell: ln w(u) - max for u = lo .. lo + size - 1.
struct CellWeights {
  std::int64_t lo = 0;
  std::vector<double> lw;
};

struct ExactCell {
  const std::int64_t* row;
  std::int64_t ilo, ihi;  // support of u
  std::int64_t mode;
  double lmax;            // ln w(mode)
};

inline double cell_lw(const std::int64_t* row, const int* s, int size, std::int64_t u) {
  double v = 0.0;
  for (int x = 0; x < size; ++x) v -= lgamma_safe(static_cast<double>(row[x] - u * s[x]) + 1.0);
  return v;
}

// Mode of the log-concave cell weight: the largest u in [lo, hi] with ln w(u) > ln w(u - 1),
// i.e. diff(u) = sum_{s=+1} ln(c - u + 1) - sum_{s=-1} ln(c + u) > 0 (decreasing in u).
std::int64_t cell_mode(const std::int64_t* row, const int* s, int size, std::int64_t lo, std::int64_t hi) {
  auto diff = [&](std::int64_t u) {
    double d = 0.0;
    for (int x = 0; x < size; ++x)
      d += s[x] > 0 ? std::log(static_cast<double>(row[x] - u + 1)) : -std::log(static_cast<double>(row[x] + u));
    return d;
  };
  std::int64_t a = lo, b = hi;  // invariant: mode in [a, b]
  while (a < b) {
    const std::int64_t mid = a + (b - a + 1) / 2;
    if (diff(mid) > 0.0) a = mid;
    else b = mid - 1;
  }
  return a;
}

// Log-space convolution (as exact_log10_p_stratified).
void log_convolve(const std::vector<double>& a, const std::vector<double>& b, std::vector<double>& out) {
  const std::size_t na = a.size(), nb = b.size();
  out.assign(na + nb - 1, -kInf);
  for (std::size_t t = 0; t < na + nb - 1; ++t) {
    const std::size_t i0 = t + 1 > nb ? t + 1 - nb : 0, i1 = std::min(t, na - 1);
    double m = -kInf;
    for (std::size_t i = i0; i <= i1; ++i) m = std::max(m, a[i] + b[t - i]);
    if (m == -kInf) continue;
    double sum = 0.0;
    for (std::size_t i = i0; i <= i1; ++i) sum += std::exp(a[i] + b[t - i] - m);
    out[t] = m + std::log(sum);
  }
}

}  // namespace

ContrastExact exact_log10_p_contrast(const std::int64_t* cells, const SampleStrata& st, int k,
                                     std::int64_t max_points) {
  ContrastExact res;
  const int size = 1 << k;
  const int G = st.n_groups;
  std::vector<std::vector<int>> rows(static_cast<std::size_t>(G));
  for (int h = 0; h < st.n_strata(); ++h) {
    const int g = st.group[static_cast<std::size_t>(h)];
    if (g < 0) continue;
    if (informative(cells + (static_cast<std::size_t>(h) << k), k, st.min_stratum_size))
      rows[static_cast<std::size_t>(g)].push_back(h);
  }
  std::vector<int> gid;
  for (int g = 0; g < G; ++g)
    if (!rows[static_cast<std::size_t>(g)].empty()) gid.push_back(g);
  if (gid.size() < 2) return res;
  if (gid.size() == 2 && rows[static_cast<std::size_t>(gid[0])].size() == 1 &&
      rows[static_cast<std::size_t>(gid[1])].size() == 1) {
    const std::int64_t* c0 = cells + (static_cast<std::size_t>(rows[static_cast<std::size_t>(gid[0])][0]) << k);
    const std::int64_t* c1 = cells + (static_cast<std::size_t>(rows[static_cast<std::size_t>(gid[1])][0]) << k);
    std::int64_t lo0, hi0, lo1, hi1;
    interval(c0, k, lo0, hi0);
    interval(c1, k, lo1, hi1);
    const std::int64_t n = std::min(hi0, -lo1) - std::max(lo0, -hi1) + 1;
    res.work = n;
    if (n > max_points) {
      res.capped = true;
      res.log10_p = std::numeric_limits<double>::quiet_NaN();
      return res;
    }
    res.log10_p = exact_log10_p_contrast2(c0, c1, k, st.min_stratum_size);
    return res;
  }
  int s[64];
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  auto cap = [&]() {
    res.capped = true;
    res.log10_p = std::numeric_limits<double>::quiet_NaN();
    return res;
  };
  // Cells: support, mode, gap of the observed point, truncation level.
  std::vector<ExactCell> ec;
  double D = 0.0, Lam = 0.0;
  for (int g : gid)
    for (int h : rows[static_cast<std::size_t>(g)]) {
      ExactCell e;
      e.row = cells + (static_cast<std::size_t>(h) << k);
      interval(e.row, k, e.ilo, e.ihi);
      e.mode = cell_mode(e.row, s, size, e.ilo, e.ihi);
      e.lmax = cell_lw(e.row, s, size, e.mode);
      D += e.lmax - cell_lw(e.row, s, size, 0);
      Lam += std::log(static_cast<double>(e.ihi - e.ilo + 1));
      res.work += 64;
      ec.push_back(e);
    }
  const double T = D + Lam + std::log(static_cast<double>(ec.size())) + 40.0;
  // Groups: truncated cell weights, convolved.
  std::vector<std::int64_t> glo;
  std::vector<std::vector<double>> gw;
  std::vector<double> tmp;
  std::size_t ci = 0;
  for (int g : gid) {
    std::int64_t lo = 0;
    std::vector<double> dist;
    for (std::size_t r = 0; r < rows[static_cast<std::size_t>(g)].size(); ++r, ++ci) {
      const ExactCell& e = ec[ci];
      // Walk out from the mode while ln w >= lmax - T (log-concave: monotone on each side).
      std::vector<double> left, right;
      for (std::int64_t u = e.mode; u >= e.ilo; --u) {
        const double v = cell_lw(e.row, s, size, u) - e.lmax;
        if (++res.work > max_points) return cap();
        if (v < -T) break;
        left.push_back(v);
      }
      for (std::int64_t u = e.mode + 1; u <= e.ihi; ++u) {
        const double v = cell_lw(e.row, s, size, u) - e.lmax;
        if (++res.work > max_points) return cap();
        if (v < -T) break;
        right.push_back(v);
      }
      std::vector<double> w(left.rbegin(), left.rend());
      w.insert(w.end(), right.begin(), right.end());
      const std::int64_t wlo = e.mode - static_cast<std::int64_t>(left.size()) + 1;
      if (dist.empty()) {
        dist.swap(w);
        lo = wlo;
      } else {
        res.work += static_cast<std::int64_t>(dist.size()) * static_cast<std::int64_t>(w.size());
        if (res.work > max_points) return cap();
        log_convolve(dist, w, tmp);
        dist.swap(tmp);
        lo += wlo;
      }
    }
    glo.push_back(lo);
    gw.push_back(std::move(dist));
  }
  const int Gp = static_cast<int>(gw.size());
  std::vector<double> gmax(static_cast<std::size_t>(Gp));
  double LamG = 0.0;
  for (int j = 0; j < Gp; ++j) {
    double m = -kInf;
    for (double v : gw[static_cast<std::size_t>(j)]) m = std::max(m, v);
    gmax[static_cast<std::size_t>(j)] = m;
    LamG += std::log(static_cast<double>(gw[static_cast<std::size_t>(j)].size()));
  }
  auto lwg = [&](int j, std::int64_t v) -> double {  // -inf outside the (truncated) support
    const std::int64_t i = v - glo[static_cast<std::size_t>(j)];
    const auto& w = gw[static_cast<std::size_t>(j)];
    return (i < 0 || i >= static_cast<std::int64_t>(w.size())) ? -kInf : w[static_cast<std::size_t>(i)];
  };
  double lp0 = 0.0;
  for (int j = 0; j < Gp; ++j) lp0 += lwg(j, 0);
  const double thr = lp0 + std::log1p(1e-7);
  const double prune = lp0 - LamG - 40.0;
  // suffix bounds: sum of maxima of groups j..Gp-1
  std::vector<double> suf(static_cast<std::size_t>(Gp) + 1, 0.0);
  for (int j = Gp - 1; j >= 0; --j) suf[static_cast<std::size_t>(j)] = suf[static_cast<std::size_t>(j) + 1] + gmax[static_cast<std::size_t>(j)];
  // Denominator: the convolution of all groups at 0 (every point of the truncated supports).
  double lden;
  {
    std::vector<double> dist = gw[0];
    std::int64_t lo = glo[0];
    for (int j = 1; j < Gp; ++j) {
      res.work += static_cast<std::int64_t>(dist.size()) * static_cast<std::int64_t>(gw[static_cast<std::size_t>(j)].size());
      if (res.work > max_points) return cap();
      log_convolve(dist, gw[static_cast<std::size_t>(j)], tmp);
      dist.swap(tmp);
      lo += glo[static_cast<std::size_t>(j)];
    }
    const std::int64_t i0 = -lo;
    lden = (i0 >= 0 && i0 < static_cast<std::int64_t>(dist.size())) ? dist[static_cast<std::size_t>(i0)] : -kInf;
  }
  // Numerator: points with prune <= ln P(V) <= thr (the "shell"). Levels 0 .. Gp-3 are
  // enumerated (subtrees below `prune` skipped); the last two groups a, b form a slice
  // f(v) = ln W_a(v) + ln W_b(-s - v), log-concave in v (convolutions of log-concave
  // weights are log-concave), so {part + f > thr} is an interval around the slice's mode:
  // binary searches find it and only the two flanks are walked, outwards, until below prune.
  double num = 0.0;
  bool over = false;
  const int ja = Gp - 2, jb = Gp - 1;
  auto slice = [&](std::int64_t s, double part) {
    const std::int64_t alo = glo[static_cast<std::size_t>(ja)], ahi = alo + static_cast<std::int64_t>(gw[static_cast<std::size_t>(ja)].size()) - 1;
    const std::int64_t blo = glo[static_cast<std::size_t>(jb)], bhi = blo + static_cast<std::int64_t>(gw[static_cast<std::size_t>(jb)].size()) - 1;
    const std::int64_t dlo = std::max(alo, -s - bhi), dhi = std::min(ahi, -s - blo);
    if (dlo > dhi) return;
    auto f = [&](std::int64_t v) { return part + lwg(ja, v) + lwg(jb, -s - v); };
    // mode: the largest v with f(v) > f(v - 1)
    std::int64_t a = dlo, b = dhi;
    while (a < b) {
      const std::int64_t mid = a + (b - a + 1) / 2;
      if (f(mid) > f(mid - 1)) a = mid;
      else b = mid - 1;
    }
    const std::int64_t mode = a;
    res.work += 64;
    auto walk = [&](std::int64_t v, int dir) {
      for (; v >= dlo && v <= dhi; v += dir) {
        const double lp = f(v);
        if (lp < prune) break;
        if (++res.work > max_points) {
          over = true;
          return;
        }
        if (lp <= thr) num += std::exp(lp - lp0);
      }
    };
    if (f(mode) <= thr) {
      walk(mode, -1);
      if (!over) walk(mode + 1, +1);
      return;
    }
    // left flank: the largest v in [dlo, mode) with f(v) <= thr (f increasing there)
    if (f(dlo) <= thr) {
      std::int64_t x = dlo, y = mode - 1;  // f(x) <= thr; find the last such
      while (x < y) {
        const std::int64_t mid = x + (y - x + 1) / 2;
        if (f(mid) <= thr) x = mid;
        else y = mid - 1;
      }
      walk(x, -1);
    }
    if (over) return;
    if (f(dhi) <= thr) {
      std::int64_t x = mode + 1, y = dhi;  // f(y) <= thr; find the first such
      while (x < y) {
        const std::int64_t mid = x + (y - x) / 2;
        if (f(mid) <= thr) y = mid;
        else x = mid + 1;
      }
      walk(y, +1);
    }
  };
  auto rec = [&](auto&& self, int j, std::int64_t vsum, double part) -> void {
    if (over) return;
    if (j == ja) {
      slice(vsum, part);
      return;
    }
    const auto& w = gw[static_cast<std::size_t>(j)];
    const std::int64_t lo = glo[static_cast<std::size_t>(j)];
    for (std::size_t i = 0; i < w.size(); ++i) {
      const double p2 = part + w[i];
      if (p2 + suf[static_cast<std::size_t>(j) + 1] < prune) continue;
      if (++res.work > max_points) {
        over = true;
        return;
      }
      self(self, j + 1, vsum + lo + static_cast<std::int64_t>(i), p2);
      if (over) return;
    }
  };
  rec(rec, 0, 0, 0.0);
  if (over) return cap();
  if (!(num > 0.0) || lden == -kInf) {
    res.log10_p = 0.0;
    return res;
  }
  res.log10_p = std::min(0.0, (lp0 + std::log(num) - lden) / std::log(10.0));
  return res;
}

// ---------------------------------------------------------------------------
// M11: exact stratified p by tilted, truncated linear-space convolution; conditional score
// ---------------------------------------------------------------------------
namespace {

std::atomic<std::int64_t> g_exact_counts[4];  // closed, convolution, tilted, fallback

constexpr double kUnit = 1.1102230246251565e-16;  // unit roundoff 2^-53
constexpr double kThetaMax = 1.0e4;               // tilt bracket (per unit of u)
constexpr double kMomentDepth = 50.0;             // nats below the mode kept for moments / Z
constexpr double kSolveDepth = 30.0;              // windows used only to place tilts

// Lazily evaluated log weight of one informative stratum: v(u) = ln w(u) - ln w(mode),
// w(u) = prod_x 1 / (c_x - u s_x)!, cached on a growing range [a, a + v.size()).
struct Law {
  const std::int64_t* row = nullptr;
  const int* s = nullptr;
  int size = 0;
  std::int64_t lo = 0, hi = 0, mode = 0;
  double lmax = 0.0;
  std::int64_t a = 0;
  std::vector<double> v;

  void init(const std::int64_t* r, const int* sg, int k) {
    row = r;
    s = sg;
    size = 1 << k;
    interval(r, k, lo, hi);
    mode = cell_mode(r, sg, size, lo, hi);
    lmax = cell_lw(r, sg, size, mode);
    a = mode;
    v.assign(1, 0.0);
  }
  std::int64_t b() const noexcept { return a + static_cast<std::int64_t>(v.size()) - 1; }
  double raw(std::int64_t u) const { return cell_lw(row, s, size, u) - lmax; }
  void ensure(std::int64_t ua, std::int64_t ub) {
    ua = std::max(ua, lo);
    ub = std::min(ub, hi);
    const std::int64_t ca = a, cb = b();
    if (ua >= ca && ub <= cb) return;
    const std::int64_t len = cb - ca + 1;
    std::int64_t na = ca, nb = cb;
    if (ua < ca) na = std::max(lo, std::min(ua, ca - len));
    if (ub > cb) nb = std::min(hi, std::max(ub, cb + len));
    std::vector<double> w(static_cast<std::size_t>(nb - na + 1));
    for (std::int64_t u = na; u < ca; ++u) w[static_cast<std::size_t>(u - na)] = raw(u);
    std::copy(v.begin(), v.end(), w.begin() + (ca - na));
    for (std::int64_t u = cb + 1; u <= nb; ++u) w[static_cast<std::size_t>(u - na)] = raw(u);
    v.swap(w);
    a = na;
  }
  double at(std::int64_t u) {
    if (u < a || u > b()) ensure(u, u);
    return v[static_cast<std::size_t>(u - a)];
  }
  // v(u) - v(u - 1) from logs (decreasing in u; used only to place windows).
  double diff(std::int64_t u) const {
    double d = 0.0;
    for (int x = 0; x < size; ++x)
      d += s[x] > 0 ? std::log(static_cast<double>(row[x] - u + 1)) : -std::log(static_cast<double>(row[x] + u));
    return d;
  }
  // Mode of the tilted weight w(u) e^{theta u}: the largest u with diff(u) + theta > 0.
  std::int64_t tmode(double theta) const {
    std::int64_t x = lo, y = hi;
    while (x < y) {
      const std::int64_t mid = x + (y - x + 1) / 2;
      if (diff(mid) + theta > 0.0) x = mid;
      else y = mid - 1;
    }
    return x;
  }
};

// Window of one stratum at tilt theta and depth B: val(u) = v(u) + theta (u - m), m the
// tilted mode; [wa, wb] = the points with val >= peak - B plus the first point below on each
// side. W = sum exp(val - peak) over the window; rho = an upper bound on the mass outside the
// window divided by W (log-concavity: beyond wa the weights fall at least geometrically with
// the ratio r = exp(val(wa) - val(wa + 1)), so the left tail is <= exp(val(wa) - peak) *
// min(r / (1 - r), wa - lo); likewise on the right). mean / var: tilted moments of u over the
// window.
struct Win {
  std::int64_t wa = 0, wb = 0, m = 0;
  double peak = 0.0, lnW = 0.0, rho = 0.0, mean = 0.0, var = 0.0, abs_sum = 0.0;
  std::size_t n = 0;
};

double tail_bound(double x_edge, double x_inner, double peak, std::int64_t count) {
  if (count <= 0) return 0.0;
  double r = std::exp(x_edge - x_inner) * (1.0 + 1e-6);  // slack for rounding of the weights
  const double c = static_cast<double>(count);
  const double f = (r < 1.0) ? std::min(r / (1.0 - r), c) : c;
  return std::exp(x_edge - peak) * f;
}

Win make_window(Law& L, double theta, double B, std::vector<double>* q) {
  Win w;
  const std::int64_t m = L.tmode(theta);
  w.m = m;
  // pre-fill a likely range: +- (sqrt(2B) sd + 4), sd from the curvature at m
  {
    double inv = 0.0;
    for (int x = 0; x < L.size; ++x) inv += 1.0 / (static_cast<double>(L.row[x] - m * L.s[x]) + 0.5);
    const double sd = 1.0 / std::sqrt(inv);
    const auto h = static_cast<std::int64_t>(std::ceil(std::sqrt(2.0 * B) * sd)) + 4;
    L.ensure(m - h, m + h);
  }
  auto val = [&](std::int64_t u) { return L.at(u) + theta * static_cast<double>(u - m); };
  double peak = val(m);
  std::int64_t wa = m, wb = m;
  for (std::int64_t u = m - 1; u >= L.lo; --u) {
    const double x = val(u);
    wa = u;
    if (x > peak) peak = x;
    if (x < peak - B) break;
  }
  for (std::int64_t u = m + 1; u <= L.hi; ++u) {
    const double x = val(u);
    wb = u;
    if (x > peak) peak = x;
    if (x < peak - B) break;
  }
  double W = 0.0, S1 = 0.0, S2 = 0.0;
  const std::size_t n = static_cast<std::size_t>(wb - wa + 1);
  if (q) q->resize(n);
  for (std::int64_t u = wa; u <= wb; ++u) {
    const double e = std::exp(val(u) - peak);
    const double d = static_cast<double>(u - m);
    W += e;
    S1 += e * d;
    S2 += e * d * d;
    if (q) (*q)[static_cast<std::size_t>(u - wa)] = e;
  }
  if (q)
    for (double& e : *q) e /= W;
  double tail = 0.0;
  if (wa > L.lo) tail += tail_bound(val(wa), val(wa + 1), peak, wa - L.lo);
  if (wb < L.hi) tail += tail_bound(val(wb), val(wb - 1), peak, L.hi - wb);
  w.wa = wa;
  w.wb = wb;
  w.n = n;
  w.peak = peak;
  w.lnW = std::log(W);
  w.rho = tail / W;
  const double m1 = S1 / W;
  w.mean = static_cast<double>(m) + m1;
  w.var = std::max(0.0, S2 / W - m1 * m1);
  w.abs_sum = std::fabs(peak) + std::fabs(w.lnW) +
              std::fabs(theta) * static_cast<double>(std::max(m - wa, wb - m));
  return w;
}

// Sum over strata of the tilted log normaliser K = sum_h ln sum_u w_h(u) e^{theta (u - m_h)}
// (relative to each stratum's mode weight), tilted mean and variance of T, and ref = sum m_h.
struct TiltSum {
  double K = 0.0, mean = 0.0, var = 0.0;
  std::int64_t ref = 0;
};
TiltSum tilt_sum(std::vector<Law>& laws, double theta, double B) {
  TiltSum t;
  for (Law& L : laws) {
    const Win w = make_window(L, theta, B, nullptr);
    t.K += w.peak + w.lnW;
    t.mean += w.mean;
    t.var += w.var;
    t.ref += w.m;
  }
  return t;
}

// theta with tilted mean of T close to tau (within half a unit or 0.1 sd).
double solve_mean(std::vector<Law>& laws, double tau) {
  double lo_b = -kThetaMax, hi_b = kThetaMax, th = 0.0;
  for (int it = 0; it < 200; ++it) {
    const TiltSum ts = tilt_sum(laws, th, kSolveDepth);
    const double f = ts.mean - tau;
    if (std::fabs(f) <= 0.5 + 0.1 * std::sqrt(ts.var)) return th;
    if (f > 0.0) hi_b = th;
    else lo_b = th;
    if (hi_b - lo_b <= 1e-12 * std::max(1.0, std::fabs(th))) return th;
    double nt = th - f / std::max(ts.var, 1e-300);
    if (!(nt > lo_b && nt < hi_b)) {
      if (f > 0.0) nt = (lo_b <= -kThetaMax) ? std::max(-kThetaMax, th - std::max(1.0, 2.0 * std::fabs(th))) : 0.5 * (lo_b + th);
      else nt = (hi_b >= kThetaMax) ? std::min(kThetaMax, th + std::max(1.0, 2.0 * std::fabs(th))) : 0.5 * (hi_b + th);
    }
    th = nt;
  }
  return th;
}

// Tilted truncated linear-space convolution at theta, depth B. With g_h the window weights of
// stratum h normalised to sum 1, G~ = g_1 * ... * g_S (ends below e^-B of the running maximum
// trimmed after each step; trimmed mass delta). The true G (untruncated g_h, same
// normalisation) satisfies G >= G~ pointwise and sum (G - G~) <= D = expm1(sum rho_h) +
// sum delta. ln F(t) = ln G(t) - theta (t - ref) + lnscale, F the unnormalised law of T
// (each stratum's weight relative to its mode).
struct Conv {
  double theta = 0.0;
  std::int64_t t0 = 0, ref = 0;
  std::vector<double> g;
  double lnscale = 0.0, D = 0.0, gamma = 0.0, abs_sum = 0.0;
  bool has(std::int64_t t) const noexcept { return t >= t0 && t < t0 + static_cast<std::int64_t>(g.size()); }
  double gat(std::int64_t t) const noexcept { return g[static_cast<std::size_t>(t - t0)]; }
  double lnF(std::int64_t t) const { return std::log(gat(t)) - theta * static_cast<double>(t - ref) + lnscale; }
  // bound on |ln F~(t) - ln F(t)|: rounding (gamma, constant terms) + truncation (D / G~(t))
  double err(std::int64_t t) const {
    const double x = gat(t);
    if (!(x > 0.0)) return kInf;
    return 2.0 * gamma + D / x +
           4.0 * kUnit * (abs_sum + std::fabs(theta * static_cast<double>(t - ref)) + 1.0);
  }
};

// out[i + j] += a[i] q[j] (out zeroed, na + nb - 1 entries). Four rows of a per pass, so each
// output is loaded and stored once per four products; every output is a sum of non-negative
// terms whose rounding depth is at most nb / 4 + 8 (inside the bound used for gamma).
void conv_add(const double* a, std::size_t na, const double* q, std::size_t nb, double* out) {
  auto qv = [&](std::ptrdiff_t j) { return (j >= 0 && j < static_cast<std::ptrdiff_t>(nb)) ? q[j] : 0.0; };
  std::size_t i = 0;
  for (; i + 4 <= na; i += 4) {
    const double a0 = a[i], a1 = a[i + 1], a2 = a[i + 2], a3 = a[i + 3];
    double* __restrict o = out + i;
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(nb);
    const std::ptrdiff_t mid_end = n;  // j in [3, nb): all four q indices valid
    for (std::ptrdiff_t j = 0; j < std::min<std::ptrdiff_t>(3, n + 3); ++j)
      o[j] += a0 * qv(j) + a1 * qv(j - 1) + a2 * qv(j - 2) + a3 * qv(j - 3);
    const double* __restrict q0 = q;
    for (std::ptrdiff_t j = 3; j < mid_end; ++j)
      o[j] += a0 * q0[j] + a1 * q0[j - 1] + a2 * q0[j - 2] + a3 * q0[j - 3];
    for (std::ptrdiff_t j = std::max<std::ptrdiff_t>(3, n); j < n + 3; ++j)
      o[j] += a0 * qv(j) + a1 * qv(j - 1) + a2 * qv(j - 2) + a3 * qv(j - 3);
  }
  for (; i < na; ++i) {
    const double ai = a[i];
    double* __restrict o = out + i;
    for (std::size_t j = 0; j < nb; ++j) o[j] += ai * q[j];
  }
}

Conv convolve(std::vector<Law>& laws, double theta, double B) {
  Conv c;
  c.theta = theta;
  std::vector<double> q, tmp;
  double sum_rho = 0.0, delta = 0.0, gam = 0.0;
  bool first = true;
  const double cut_rel = std::exp(-B);
  for (Law& L : laws) {
    const Win w = make_window(L, theta, B, &q);
    c.lnscale += w.peak + w.lnW;
    c.ref += w.m;
    c.abs_sum += w.abs_sum;
    sum_rho += w.rho;
    // per step: window weights (exp, normalisation: <= n + 4 roundings) and the products /
    // sums of the convolution (<= n + 2 roundings per output, all terms non-negative)
    gam += (2.0 * static_cast<double>(q.size()) + 8.0) * kUnit;
    if (first) {
      c.g = q;
      c.t0 = w.wa;
      first = false;
    } else {
      tmp.assign(c.g.size() + q.size() - 1, 0.0);
      conv_add(c.g.data(), c.g.size(), q.data(), q.size(), tmp.data());
      c.g.swap(tmp);
      c.t0 += w.wa;
    }
    double mx = 0.0;
    for (double x : c.g) mx = std::max(mx, x);
    const double cut = mx * cut_rel;
    std::size_t i0 = 0, i1 = c.g.size();
    while (i0 < i1 && c.g[i0] < cut) delta += c.g[i0++];
    while (i1 > i0 && c.g[i1 - 1] < cut) delta += c.g[--i1];
    if (i0 > 0 || i1 < c.g.size()) {
      c.g.erase(c.g.begin() + static_cast<std::ptrdiff_t>(i1), c.g.end());
      c.g.erase(c.g.begin(), c.g.begin() + static_cast<std::ptrdiff_t>(i0));
      c.t0 += static_cast<std::int64_t>(i0);
    }
  }
  c.D = std::expm1(sum_rho) * (1.0 + 4.0 * kUnit) + delta * (1.0 + 1e-12);
  c.gamma = gam;
  return c;
}

// Saddlepoint location of the far crossing: theta (d * theta >= 0) whose tilted mean c has
// K - theta (c - ref) - ln(2 pi var) / 2 = thr (the lattice saddlepoint of ln F(c)). Only used
// to place a window; the crossing itself is located on the computed convolution.
double solve_far(std::vector<Law>& laws, int d, double thr, double mu, double var0) {
  auto g = [&](double x) {
    const TiltSum ts = tilt_sum(laws, d * x, kSolveDepth);
    return ts.K - d * x * (ts.mean - static_cast<double>(ts.ref)) -
           0.5 * std::log(2.0 * M_PI * std::max(ts.var, 1e-300)) - thr;
  };
  double a = 0.0;
  double b = 2.0 * std::fabs(mu) / std::max(var0, 1e-300) + 1.0 / std::sqrt(std::max(var0, 1e-300));
  b = std::min(std::max(b, 1e-9), kThetaMax);
  double gb = g(b);
  while (gb > 0.0 && b < kThetaMax) {
    a = b;
    b = std::min(4.0 * b, kThetaMax);
    gb = g(b);
  }
  if (gb > 0.0) return d * b;
  double ga = g(a);
  for (int it = 0; it < 60; ++it) {
    if (b - a <= 1e-12 * std::max(1e-12, b)) break;
    // Illinois-free: bisection in log(theta) for wide brackets, else secant guarded
    double x = (ga > 0.0 && gb < 0.0) ? a + (b - a) * ga / (ga - gb) : 0.5 * (a + b);
    if (!(x > a && x < b) || (b > 8.0 * std::max(a, 1e-300) && a > 0.0)) x = (a > 0.0) ? std::sqrt(a * b) : 0.5 * (a + b);
    const double gx = g(x);
    if (gx > 0.0) {
      a = x;
      ga = gx;
    } else {
      b = x;
      gb = gx;
    }
    if (std::fabs(gx) < 1e-3) return d * x;
  }
  return d * 0.5 * (a + b);
}

struct TiltOut {
  int status = 0;  // 0 failed, 1 ok, 2 p = 1
  double ln_p = 0.0, err = 0.0;
  double rounding = 0.0;  // rounding part of the bound of the first window (grows with depth)
  int n_windows = 0;
};

// Crossing of the far side on a convolution: the first t (going outward in direction d,
// beyond tL) with F(t - d) > thr >= F(t), both classified beyond their error bounds.
// Returns 1 found (tR), 2 window too close to the mode (target farther out), 3 window
// beyond the crossing (target closer in), 4 crossing in an unresolved gap (target there),
// 0 nothing resolved.
int find_cross(const Conv& c, std::int64_t tL, int d, double thr, double e0, std::int64_t& tR,
               std::int64_t& target) {
  const std::int64_t first = c.t0, last = c.t0 + static_cast<std::int64_t>(c.g.size()) - 1;
  std::int64_t start = tL + d;
  bool have_in = false, have_out = false;
  std::int64_t last_in = 0, first_out = 0;
  std::int64_t t = start;
  if (d > 0 && t < first) t = first;
  if (d < 0 && t > last) t = last;
  for (; t >= first && t <= last; t += d) {
    const double f = c.lnF(t), e = c.err(t);
    if (!std::isfinite(e) || e > 1e-3) continue;
    if (f - e > thr + e0) {
      if (!have_out) {
        have_in = true;
        last_in = t;
      }
    } else if (f + e < thr - e0) {
      if (!have_out) {
        have_out = true;
        first_out = t;
        break;
      }
    }
  }
  if (have_in && have_out) {
    if (first_out == last_in + d) {
      tR = first_out;
      return 1;
    }
    target = last_in + (first_out - last_in) / 2;
    return 4;
  }
  if (have_in) {
    target = last_in;
    return 2;
  }
  if (have_out) {
    target = first_out;
    return 3;
  }
  return 0;
}

// Tail sum on a convolution: ln sum over t with d_tail * (t - tb) >= 0 of F(t) (d_tail the
// direction away from the mode), and its relative error bound. Requires d_tail * theta >= 0
// so that the tilt factor exp(-theta (t - tb)) is <= 1 on the tail: the mass that truncation
// removed from the tail is then at most D.
void tail_sum(const Conv& c, std::int64_t tb, int d_tail, double& ln_sum, double& err) {
  double sum = 0.0;
  std::size_t n = 0;
  for (std::size_t i = 0; i < c.g.size(); ++i) {
    const std::int64_t t = c.t0 + static_cast<std::int64_t>(i);
    if (d_tail * (t - tb) < 0) continue;
    sum += c.g[i] * std::exp(-c.theta * static_cast<double>(t - tb));
    ++n;
  }
  if (!(sum > 0.0)) {
    ln_sum = -kInf;
    err = kInf;
    return;
  }
  ln_sum = std::log(sum) - c.theta * static_cast<double>(tb - c.ref) + c.lnscale;
  err = 2.0 * c.gamma + c.D / sum + (static_cast<double>(n) + 4.0) * 2.0 * kUnit +
        4.0 * kUnit * (c.abs_sum + std::fabs(c.theta * static_cast<double>(tb - c.ref)) + 1.0);
}

TiltOut tilted_attempt(std::vector<Law>& laws, double B, double lnZ, double eZ, double mu,
                       double var0, std::int64_t loT, std::int64_t hiT, double lnF_lo,
                       double lnF_hi, bool zero_tilt) {
  TiltOut out;
  // zero_tilt: one untilted convolution serves both tails (|mu| within a few sd)
  double th0 = zero_tilt ? 0.0 : solve_mean(laws, 0.0);
  Conv c0 = convolve(laws, th0, B);
  ++out.n_windows;
  out.rounding = 2.0 * c0.gamma;
  auto lnFat = [&](const Conv& c, std::int64_t t, double& e) -> double {
    if (t < loT || t > hiT) {
      e = 0.0;
      return -kInf;
    }
    if (!c.has(t)) {
      e = kInf;
      return std::nan("");
    }
    e = c.err(t);
    return c.lnF(t);
  };
  int d = 0;
  double lnF0 = 0.0, e0 = 0.0, thr = 0.0;
  for (int pass = 0; pass < 2; ++pass) {
    if (!c0.has(0)) return out;
    lnF0 = c0.lnF(0);
    e0 = c0.err(0);
    if (!(e0 <= 1e-6)) return out;
    thr = lnF0 + std::log1p(1e-7);
    double ep, em;
    const double fp = lnFat(c0, 1, ep), fm = lnFat(c0, -1, em);
    if (std::isnan(fp) || std::isnan(fm)) return out;
    if (fp - ep > lnF0 + e0) d = +1;
    else if (fm - em > lnF0 + e0) d = -1;
    else if (fp + ep < lnF0 - e0 && fm + em < lnF0 - e0) {
      out.status = 2;  // 0 is the mode: every point is selected
      return out;
    } else {
      return out;  // ambiguous
    }
    if (d * c0.theta <= 0.0) break;
    // the near tail needs d * theta <= 0: recompute untilted
    c0 = convolve(laws, 0.0, B);
    ++out.n_windows;
  }
  if (d * c0.theta > 0.0) return out;
  // near crossing: walk from 0 towards the mode while F <= thr
  std::int64_t tL = 0;
  {
    double prev = lnF0, eprev = e0;
    for (std::int64_t t = d;; t += d) {
      double e;
      const double f = lnFat(c0, t, e);
      if (f == -kInf) {  // support ends with every point selected
        out.status = 2;
        return out;
      }
      if (std::isnan(f) || !(e <= 1e-3)) return out;
      if (f - e > thr + e0) break;
      if (f + e < thr - e0) {
        if (f + e < prev - eprev) {  // past the mode without exceeding thr
          out.status = 2;
          return out;
        }
        tL = t;
        prev = f;
        eprev = e;
        continue;
      }
      return out;  // ambiguous
    }
  }
  double ln_near, e_near;
  tail_sum(c0, tL, -d, ln_near, e_near);
  if (!std::isfinite(ln_near)) return out;
  // far side
  double ln_far = -kInf, e_far = 0.0;
  const double lnF_end = d > 0 ? lnF_hi : lnF_lo;
  const double tie = e0 + 1e-12;
  if (lnF_end > thr + tie) {
    // the far end of the support is above the threshold: no far tail
  } else if (lnF_end >= thr - tie) {
    return out;  // ambiguous
  } else {
    bool done = false;
    std::int64_t tR = 0, target = 0;
    if (c0.theta == 0.0 && find_cross(c0, tL, d, thr, e0, tR, target) == 1) {
      tail_sum(c0, tR, d, ln_far, e_far);
      done = std::isfinite(ln_far);
    }
    if (!done) {
      double thR = solve_far(laws, d, thr, mu, var0);
      int same = 0;
      std::int64_t last_target = std::numeric_limits<std::int64_t>::min();
      for (int it = 0; it < 30 && !done; ++it) {
        if (d * thR < 0.0) thR = 0.0;
        const Conv cR = convolve(laws, thR, B);
        ++out.n_windows;
        const int st = find_cross(cR, tL, d, thr, e0, tR, target);
        if (st == 1) {
          tail_sum(cR, tR, d, ln_far, e_far);
          if (!std::isfinite(ln_far)) return out;
          done = true;
          break;
        }
        if (st == 0) return out;
        if (target == last_target && ++same >= 2) return out;
        last_target = target;
        // move the window: centre the tilt at the target (beyond it when the window stays
        // on the near side of the crossing)
        thR = solve_mean(laws, static_cast<double>(target));
      }
      if (!done) return out;
    }
  }
  const double ln_num = (ln_far == -kInf) ? ln_near
                        : std::max(ln_near, ln_far) + std::log1p(std::exp(-std::fabs(ln_near - ln_far)));
  out.ln_p = std::min(0.0, ln_num - lnZ);
  out.err = std::max(e_near, ln_far == -kInf ? 0.0 : e_far) + eZ + 8.0 * kUnit;
  out.status = 1;
  return out;
}

TiltOut exact_tilted(const std::vector<const std::int64_t*>& rows, int k) {
  int s[64];
  const int size = 1 << k;
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  std::vector<Law> laws(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) laws[i].init(rows[i], s, k);
  double lnZ = 0.0, eZ = 0.0, mu = 0.0, var0 = 0.0, abs_sum = 0.0;
  std::int64_t loT = 0, hiT = 0;
  double lnF_lo = 0.0, lnF_hi = 0.0;
  for (Law& L : laws) {
    const Win w = make_window(L, 0.0, kMomentDepth, nullptr);
    lnZ += w.peak + w.lnW;
    eZ += w.rho + (2.0 * static_cast<double>(w.n) + 8.0) * kUnit;
    abs_sum += w.abs_sum;
    mu += w.mean;
    var0 += w.var;
    loT += L.lo;
    hiT += L.hi;
    lnF_lo += L.raw(L.lo);
    lnF_hi += L.raw(L.hi);
  }
  eZ += 4.0 * kUnit * (abs_sum + 1.0);
  // attempts: one untilted window when the observed point is within 3.5 sd of the mean
  // (both crossings are then well inside it), then tilted windows with growing depth
  static constexpr double kDepths[] = {40.0, 40.0, 70.0, 110.0, 170.0, 260.0};
  const bool central = std::fabs(mu) <= 3.5 * std::sqrt(var0);
  TiltOut best;
  int nw = 0;
  for (int ai = central ? 0 : 1; ai < 6; ++ai) {
    const double B = kDepths[ai];
    TiltOut r = tilted_attempt(laws, B, lnZ, eZ, mu, var0, loT, hiT, lnF_lo, lnF_hi, ai == 0);
    nw += r.n_windows;
    r.n_windows = nw;
    if (r.status == 2) {
      r.ln_p = 0.0;
      r.err = 0.0;
      return r;
    }
    if (r.status == 1 && r.err <= kExactTiltedMaxLnError) return r;
    best = r;
    // deeper windows only add rounding: give up once rounding alone exceeds the bound
    if (r.rounding > 0.5 * kExactTiltedMaxLnError) break;
  }
  best.status = 0;
  best.n_windows = nw;
  return best;
}

}  // namespace

StratExactResult exact_stratified(const std::int64_t* cells, int n_strata, int k,
                                  std::int64_t min_stratum_size, StratExactMethod method,
                                  double switch_pairs) {
  StratExactResult r;
  std::vector<const std::int64_t*> rows;
  for (int h = 0; h < n_strata; ++h) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    if (informative(row, k, min_stratum_size)) rows.push_back(row);
  }
  if (rows.size() <= 1) {
    r.log10_p = rows.empty() ? 0.0 : exact_log10_p(rows[0], k);
    g_exact_counts[0].fetch_add(1, std::memory_order_relaxed);
    return r;
  }
  double pairs = 0.0, cum = 0.0;
  for (const std::int64_t* row : rows) {
    std::int64_t lo, hi;
    interval(row, k, lo, hi);
    const double n = static_cast<double>(hi - lo) + 1.0;
    if (cum > 0.0) {
      pairs += cum * n;
      cum += n - 1.0;
    } else {
      cum = n;
    }
  }
  r.pair_terms = pairs;
  const bool tilt = method == StratExactMethod::tilted ||
                    (method == StratExactMethod::automatic && pairs > switch_pairs);
  if (tilt) {
    const TiltOut t = exact_tilted(rows, k);
    r.n_windows = t.n_windows;
    if (t.status != 0) {
      r.method = 2;
      r.log10_p = std::min(0.0, t.ln_p / std::log(10.0));
      r.error_bound = t.err;
      g_exact_counts[2].fetch_add(1, std::memory_order_relaxed);
      return r;
    }
    r.fallback = true;
    g_exact_counts[3].fetch_add(1, std::memory_order_relaxed);
  }
  r.method = 1;
  r.log10_p = exact_log10_p_stratified_conv(cells, n_strata, k, min_stratum_size);
  g_exact_counts[1].fetch_add(1, std::memory_order_relaxed);
  return r;
}

double exact_log10_p_stratified(const std::int64_t* cells, int n_strata, int k,
                                std::int64_t min_stratum_size) {
  return exact_stratified(cells, n_strata, k, min_stratum_size).log10_p;
}

void exact_stratified_counters(std::int64_t out[4]) noexcept {
  for (int i = 0; i < 4; ++i) out[i] = g_exact_counts[i].load(std::memory_order_relaxed);
}

void reset_exact_stratified_counters() noexcept {
  for (auto& c : g_exact_counts) c.store(0, std::memory_order_relaxed);
}

CondScore conditional_score(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size) {
  CondScore c;
  int s[64];
  const int size = 1 << k;
  for (int x = 0; x < size; ++x) s[x] = sign_g2(x, k);
  for (int h = 0; h < n_strata; ++h) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    if (!informative(row, k, min_stratum_size)) continue;
    Law L;
    L.init(row, s, k);
    const Win w = make_window(L, 0.0, kMomentDepth, nullptr);
    c.sum_mean += w.mean;
    c.sum_var += w.var;
    ++c.n_informative;
  }
  if (c.n_informative == 0 || !(c.sum_var > 0.0)) return c;
  c.z = c.sum_mean / std::sqrt(c.sum_var);
  c.log10_p = asymptotic_log10_p(c.z * c.z);
  return c;
}

double mean_min_fitted_cell(const std::int64_t* cells, int n_strata, int k,
                            std::int64_t min_stratum_size, const double* delta_null) {
  const int size = 1 << k;
  double sum = 0.0;
  int n = 0;
  for (int h = 0; h < n_strata; ++h) {
    const std::int64_t* row = cells + (static_cast<std::size_t>(h) << k);
    if (!informative(row, k, min_stratum_size)) continue;
    const double d = delta_null[h];
    double mn = kInf;
    for (int x = 0; x < size; ++x)
      mn = std::min(mn, static_cast<double>(row[x]) - d * static_cast<double>(sign_g2(x, k)));
    sum += mn;
    ++n;
  }
  return n > 0 ? sum / n : 0.0;
}

}  // namespace hgsse
