#include "core/strata.hpp"

#include <omp.h>

#include <algorithm>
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
double exact_log10_p_stratified(const std::int64_t* cells, int n_strata, int k,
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

}  // namespace hgsse
