#include "core/stats.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include <math.h>  // lgamma_r

// Fixed-size scratch arrays below are filled for x < 2^k before use; GCC cannot see that.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

namespace hgsse {

Metric parse_metric(const std::string& name) {
  if (name == "g2") return Metric::g2;
  if (name == "coinfo") return Metric::coinfo;
  if (name == "parity") return Metric::parity;
  throw std::invalid_argument("unknown metric '" + name + "'");
}

const char* metric_name(Metric m) noexcept {
  switch (m) {
    case Metric::g2: return "g2";
    case Metric::coinfo: return "coinfo";
    case Metric::parity: return "parity";
  }
  return "?";
}

namespace {

inline int sign_g2(int x, int k) noexcept { return ((k - std::popcount(static_cast<unsigned>(x))) & 1) ? -1 : 1; }

constexpr std::int64_t kNlognTable = 1 << 16;

struct NlognTable {
  std::vector<double> v;
  NlognTable() : v(static_cast<std::size_t>(kNlognTable)) {
    v[0] = 0.0;
    for (std::int64_t n = 1; n < kNlognTable; ++n) {
      const double d = static_cast<double>(n);
      v[static_cast<std::size_t>(n)] = d * std::log2(d);
    }
  }
};

// Built at load time (namespace scope: no per-call initialisation guard).
const NlognTable g_nlogn;
inline const NlognTable& nlogn_table() { return g_nlogn; }

struct LnTable {
  std::vector<double> v;
  LnTable() : v(static_cast<std::size_t>(kNlognTable)) {
    v[0] = -std::numeric_limits<double>::infinity();
    for (std::int64_t n = 1; n < kNlognTable; ++n) v[static_cast<std::size_t>(n)] = std::log(static_cast<double>(n));
  }
};

const LnTable g_ln;
inline const LnTable& ln_table() { return g_ln; }

double log_ndtr(double x) {
  // log Phi(x), stable in the lower tail (as scipy.special.log_ndtr).
  if (x > 6.0) return std::log1p(-0.5 * std::erfc(x / std::sqrt(2.0)));
  if (x > -20.0) return std::log(0.5 * std::erfc(-x / std::sqrt(2.0)));
  const double x2 = x * x;
  double term = 1.0, sum = 1.0;
  for (int n = 1; n < 100; ++n) {
    term *= -(2.0 * n - 1.0) / x2;
    const double next = sum + term;
    if (next == sum) break;
    sum = next;
  }
  return -0.5 * x2 - std::log(-x) - 0.5 * std::log(2.0 * M_PI) + std::log(sum);
}

inline double lgamma_safe(double x) {
  int sg;
  return ::lgamma_r(x, &sg);
}

}  // namespace

namespace {

// Natural log of n doubles: musl/fdlibm __ieee754_log (< 1 ulp) written branch-free so GCC
// vectorises the loop (AVX-512 with -march=native). Scalar and vector lanes execute the same
// IEEE operations, so results do not depend on vectorisation. Inputs that are not positive
// normal finite numbers (0, subnormal, inf, NaN, negative) are recomputed with std::log.
void log_array(const double* __restrict in, double* __restrict out, int n) noexcept {
  constexpr double ln2_hi = 6.93147180369123816490e-01, ln2_lo = 1.90821492927058770002e-10;
  constexpr double Lg1 = 6.666666666666735130e-01, Lg2 = 3.999999999940941908e-01,
                   Lg3 = 2.857142874366239149e-01, Lg4 = 2.222219843214978396e-01,
                   Lg5 = 1.818357216161805012e-01, Lg6 = 1.531383769920937332e-01,
                   Lg7 = 1.479819860511658591e-01;
  std::int64_t bad = 0;
#pragma omp simd reduction(| : bad)
  for (int i = 0; i < n; ++i) {
    const double xin = in[i];
    bad |= static_cast<std::int64_t>(xin < 2.2250738585072014e-308) |
           static_cast<std::int64_t>(xin > 1.7976931348623157e308) |
           static_cast<std::int64_t>(xin != xin);
    std::uint64_t u = std::bit_cast<std::uint64_t>(xin);
    std::uint64_t hx = (u >> 32) + (0x3ff00000u - 0x3fe6a09eu);
    const std::int64_t kexp = static_cast<std::int64_t>(hx >> 20) - 0x3ff;
    hx = (hx & 0x000fffffu) + 0x3fe6a09eu;
    u = (hx << 32) | (u & 0xffffffffu);
    const double x = std::bit_cast<double>(u);
    const double f = x - 1.0;
    const double hfsq = 0.5 * f * f;
    const double sv = f / (2.0 + f);
    const double z = sv * sv;
    const double w = z * z;
    const double t1 = w * (Lg2 + w * (Lg4 + w * Lg6));
    const double t2 = z * (Lg1 + w * (Lg3 + w * (Lg5 + w * Lg7)));
    const double R = t2 + t1;
    const double dk = static_cast<double>(kexp);
    out[i] = sv * (hfsq + R) + dk * ln2_lo - hfsq + f + dk * ln2_hi;
  }
  if (bad)
    for (int i = 0; i < n; ++i)
      if (!(in[i] >= 2.2250738585072014e-308 && in[i] <= 1.7976931348623157e308)) out[i] = std::log(in[i]);
}

}  // namespace

double log_fast(double x) noexcept {
  double y;
  log_array(&x, &y, 1);
  return y;
}

void log_n(const double* in, double* out, int n) noexcept { log_array(in, out, n); }

double nlog2n(std::int64_t n) noexcept {
  if (n < kNlognTable) return n <= 0 ? 0.0 : nlogn_table().v[static_cast<std::size_t>(n)];
  const double d = static_cast<double>(n);
  return d * std::log2(d);
}

G2Result g2(const std::int64_t* cells, int k) {
  const int size = 1 << k;
  double c[64], s[64];
  double lo_min = std::numeric_limits<double>::infinity(), hi_min = lo_min;
  for (int x = 0; x < size; ++x) {
    c[x] = static_cast<double>(cells[x]);
    s[x] = sign_g2(x, k);
    if (s[x] < 0) lo_min = std::min(lo_min, c[x]);
    else hi_min = std::min(hi_min, c[x]);
  }
  const double lo = -lo_min, hi = hi_min;
  if (lo == 0.0 && hi == 0.0) return G2Result{0.0, 0.0, 0.0, true};

  // Bracketed Newton with bisection fallback (reference._solve_delta).
  const double width = hi - lo;
  const double tol = 1e-12 * width;
  double a = lo, b = hi;
  double d = (lo < 0.0 && 0.0 < hi) ? 0.0 : 0.5 * (lo + hi);
  double result = d;
  bool done = false;
  double m[64], lm[64];
  for (int it = 0; it < 200; ++it) {
    for (int x = 0; x < size; ++x) m[x] = c[x] - d * s[x];
    log_array(m, lm, size);
    double f = 0.0, fp = 0.0;
    for (int x = 0; x < size; ++x) {
      f += s[x] * lm[x];
      fp -= 1.0 / m[x];
    }
    if (f == 0.0) {
      result = d;
      done = true;
      break;
    }
    if (f > 0.0) a = d;
    else b = d;
    double step = f / fp;
    double d_new = d - step;
    if (!(a < d_new && d_new < b)) {
      d_new = 0.5 * (a + b);
      step = d - d_new;
    }
    if (std::fabs(step) <= tol || (b - a) <= tol) {
      result = d_new;
      done = true;
      break;
    }
    d = d_new;
  }
  if (!done) result = d;
  d = result;

  double ratio[64];
  for (int x = 0; x < size; ++x) {
    m[x] = c[x] - d * s[x];
    ratio[x] = c[x] > 0.0 ? c[x] / m[x] : 1.0;
  }
  log_array(ratio, lm, size);
  double sum = 0.0;
  for (int x = 0; x < size; ++x) {
    if (c[x] > 0.0) sum += c[x] * lm[x] - c[x] + m[x];
    else sum += m[x];
  }
  const double G = std::max(0.0, 2.0 * sum);
  const double z = (d != 0.0) ? std::copysign(std::sqrt(G), d) : 0.0;
  return G2Result{G, d, z, false};
}

// Upper bounds on G2 (scan skipping only).
//
// G2 = 2 min_{q in E} D(c || q), where E = positive tables with no k-way interaction
// (sum_x s_x ln q_x = 0) and D(c||q) = sum_x [c ln(c/q) - c + q] (zero cells contribute q),
// because the no-k-way MLE m* is the I-projection of c onto E (Poisson / multinomial MLE).
// Hence 2 D(c||q) >= G2 for ANY positive q in E. Both bounds evaluate D exactly for a q
// obtained by tilting a positive base table b: q = b exp(-lambda s), lambda = 2^-k sum s ln b.
namespace {

inline double ln_int_or_half(std::int64_t c, bool half) {
  // ln(c) or ln(c + 1/2) = ln(2c + 1) - ln 2, from the table when possible.
  const std::int64_t n = half ? 2 * c + 1 : c;
  double l = (n < kNlognTable) ? ln_table().v[static_cast<std::size_t>(n)]
                               : std::log(static_cast<double>(n));
  return half ? l - M_LN2 : l;
}

inline double c_ln_c(std::int64_t c) { return nlog2n(c) * M_LN2; }

// 2 D(c || q) with ln q_x = lnb_x - lambda s_x, q_x = exp(ln q_x).
inline double two_div_tilted(const std::int64_t* cells, int k, const double* lnb,
                             const double* b) {
  const int size = 1 << k;
  double lam = 0.0;
  for (int x = 0; x < size; ++x) lam += sign_g2(x, k) * lnb[x];
  lam /= size;
  const double e_pos = std::exp(-lam), e_neg = std::exp(lam);
  double D = 0.0;
  for (int x = 0; x < size; ++x) {
    const int sx = sign_g2(x, k);
    const double q = b[x] * (sx > 0 ? e_pos : e_neg);
    const std::int64_t c = cells[x];
    if (c > 0) {
      const double cd = static_cast<double>(c);
      D += c_ln_c(c) - cd * (lnb[x] - lam * sx) - cd + q;
    } else {
      D += q;
    }
  }
  return 2.0 * D;
}

}  // namespace

double g2_upper_bound(const std::int64_t* cells, int k) noexcept {
  // b = c (+ 1/2 if any cell is zero): no libm log for counts < 2^16.
  const int size = 1 << k;
  bool any_zero = false;
  for (int x = 0; x < size; ++x) {
    if (cells[x] < 0) return std::numeric_limits<double>::infinity();
    any_zero |= (cells[x] == 0);
  }
  if (!any_zero) {
    // q = c exp(-lambda s): c ln(c/q) = lambda s c, so
    // D = lambda (N+ - N-) - N + N+ e^-lambda + N- e^lambda.
    const double* lt = ln_table().v.data();
    double lam = 0.0, Np = 0.0, Nm = 0.0;
    for (int x = 0; x < size; ++x) {
      const std::int64_t c = cells[x];
      const double l = (c < kNlognTable) ? lt[c] : std::log(static_cast<double>(c));
      if (sign_g2(x, k) > 0) {
        lam += l;
        Np += static_cast<double>(c);
      } else {
        lam -= l;
        Nm += static_cast<double>(c);
      }
    }
    lam /= size;
    const double D = lam * (Np - Nm) - (Np + Nm) + Np * std::exp(-lam) + Nm * std::exp(lam);
    return 2.0 * D;
  }
  double lnb[64], b[64];
  for (int x = 0; x < size; ++x) {
    lnb[x] = ln_int_or_half(cells[x], true);
    b[x] = static_cast<double>(cells[x]) + 0.5;
  }
  return two_div_tilted(cells, k, lnb, b);
}

double g2_upper_bound_refined(const std::int64_t* cells, int k) noexcept {
  // b = c + alpha - delta1 s: one Newton step of the delta equation from 0 (on c + alpha),
  // i.e. close to the MLE, then tilted into E. Tight to second order near m*.
  const int size = 1 << k;
  bool any_zero = false;
  for (int x = 0; x < size; ++x) {
    if (cells[x] < 0) return std::numeric_limits<double>::infinity();
    any_zero |= (cells[x] == 0);
  }
  const double alpha = any_zero ? 0.5 : 0.0;
  double f0 = 0.0, inv = 0.0;
  for (int x = 0; x < size; ++x) {
    const double bx = static_cast<double>(cells[x]) + alpha;
    f0 += sign_g2(x, k) * ln_int_or_half(cells[x], any_zero);
    inv += 1.0 / bx;
  }
  double d1 = f0 / inv;
  double lnb[64], b[64];
  for (int attempt = 0; attempt < 4; ++attempt, d1 *= 0.5) {
    bool ok = true;
    for (int x = 0; x < size && ok; ++x) {
      b[x] = static_cast<double>(cells[x]) + alpha - d1 * sign_g2(x, k);
      ok = b[x] > 0.0;
    }
    if (!ok) continue;
    log_array(b, lnb, size);
    return two_div_tilted(cells, k, lnb, b);
  }
  return std::numeric_limits<double>::infinity();
}

double coinfo(const std::int64_t* cells, int k) {
  const int size = 1 << k;
  std::int64_t N = 0;
  for (int x = 0; x < size; ++x) N += cells[x];
  if (N <= 0) return 0.0;
  const double Nd = static_cast<double>(N);
  const double log2N = std::log2(Nd);
  // marg[T][y] (y a submask of T) = number of samples whose values on the sites of T spell y.
  // Computed from the superset T | b (b = lowest bit not in T) by summing out site b:
  // 3^k additions in total. Rows are only written / read at submasks of T.
  std::int64_t marg[64][64];
  const int full = size - 1;
  for (int x = 0; x < size; ++x) marg[full][x] = cells[x];
  double total = 0.0;
  for (int T = full; T >= 1; --T) {
    if (T != full) {
      const int b = (~T) & -(~T) & full;  // lowest bit not in T
      const std::int64_t* src = marg[T | b];
      std::int64_t* dst = marg[T];
      int y = T;
      while (true) {
        dst[y] = src[y] + src[y | b];
        if (y == 0) break;
        y = (y - 1) & T;
      }
    }
    double e = 0.0;
    int y = T;
    while (true) {
      e += nlog2n(marg[T][y]);
      if (y == 0) break;
      y = (y - 1) & T;
    }
    const double H = log2N - e / Nd;
    total += (std::popcount(static_cast<unsigned>(T)) & 1) ? H : -H;
  }
  return total;
}

double parity(const std::int64_t* cells, int k) {
  const int size = 1 << k;
  std::int64_t S = 0, N = 0;
  for (int x = 0; x < size; ++x) {
    N += cells[x];
    S += (std::popcount(static_cast<unsigned>(x)) & 1) ? -cells[x] : cells[x];
  }
  return static_cast<double>(S) / static_cast<double>(N);
}

double exact_log10_p(const std::int64_t* cells, int k) {
  const int size = 1 << k;
  std::int64_t lo_min = std::numeric_limits<std::int64_t>::max(), hi_min = lo_min;
  int s[64];
  for (int x = 0; x < size; ++x) {
    s[x] = sign_g2(x, k);
    if (s[x] < 0) lo_min = std::min(lo_min, cells[x]);
    else hi_min = std::min(hi_min, cells[x]);
  }
  const std::int64_t ulo = -lo_min, uhi = hi_min;
  if (ulo > 0 || uhi < 0) throw std::invalid_argument("table has negative cells");
  if (uhi - ulo >= (std::int64_t{1} << 32))
    throw std::invalid_argument("exact p-value support too large (> 2^32 tables)");
  const std::size_t n = static_cast<std::size_t>(uhi - ulo) + 1;
  std::vector<double> logP;
  logP.reserve(n);
  double mx = -std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < n; ++i) {
    const std::int64_t u = ulo + static_cast<std::int64_t>(i);
    double lp = 0.0;
    for (int x = 0; x < size; ++x)
      lp -= lgamma_safe(static_cast<double>(cells[x] - u * s[x]) + 1.0);
    logP.push_back(lp);
    mx = std::max(mx, lp);
  }
  const double lp0 = logP[static_cast<std::size_t>(-ulo)];
  const double thr = lp0 + std::log1p(1e-7);
  double max_sel = -std::numeric_limits<double>::infinity();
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

double asymptotic_log10_p(double g2_value) {
  const double g = std::max(0.0, g2_value);
  const double lp = std::log(2.0) + log_ndtr(-std::sqrt(g));
  return std::min(0.0, lp / std::log(10.0));
}

int hist_bin(double v) noexcept {
  if (!(v == v)) return 0;
  const double t = std::floor((v + 12.0) * 20.0);
  if (t >= 0.0 && t < static_cast<double>(kHistInner)) return static_cast<int>(t) + 1 + kHistTail;
  // Tail: |v| >= 12 (v >= 12 or v < -12).
  const std::uint64_t u = std::bit_cast<std::uint64_t>(std::fabs(v));
  const int E = static_cast<int>((u >> 52) & 0x7ff) - 1023;
  const int top2 = static_cast<int>((u >> 50) & 3);
  // 0 for |v| in [12, 14), >= kHistTail for |v| >= 65536; clamped at 0 for a v just below
  // 12 whose (v + 12) * 20 rounds up to 480.
  const int j = std::max(0, 4 * E + top2 - 14);
  if (v > 0.0) return j >= kHistTail ? kHistBins - 1 : kHistInner + kHistTail + 1 + j;
  return j >= kHistTail ? 0 : kHistTail - j;
}

Score metric_score(Metric m, const std::int64_t* cells, int k) {
  switch (m) {
    case Metric::g2: {
      const G2Result r = g2(cells, k);
      return Score{r.g2, r.z};
    }
    case Metric::coinfo: {
      const double v = std::fabs(coinfo(cells, k));
      return Score{v, v};
    }
    case Metric::parity: {
      const double v = std::fabs(parity(cells, k));
      return Score{v, v};
    }
  }
  return Score{};
}

}  // namespace hgsse
