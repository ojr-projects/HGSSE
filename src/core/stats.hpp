// Statistics on 2^k cell tables (spec §4.2–4.6, conventions §12).
//
// The executable definitions are in python/hgsse/reference.py; this file reproduces them in
// double precision:
//   * g2:      log-linear k-way interaction LRT. Sign vector s_x = (-1)^(k - popcount x)
//              (all-ones cell +1). delta* = root of sum_x s_x ln(c_x - delta s_x) on the open
//              interval (-min_{s=-1} c, min_{s=+1} c), found by bracketed Newton with bisection
//              fallback (start 0 if inside the interval, else the midpoint; stop when the step
//              or the bracket is <= 1e-12 * interval width, or f == 0; at most 200 iterations).
//              G2 = 2 sum_x [c ln(c/m) - c + m] (zero cells contribute m), clamped at 0;
//              z = sign(delta) sqrt(G2). Unidentifiable (both a +cell and a -cell zero):
//              G2 = delta = z = 0.
//   * coinfo:  sum_{T != 0} (-1)^{|T|-1} H(T) in bits, plug-in entropies, 0 log 0 = 0.
//   * parity:  (1/N) sum_x (-1)^popcount(x) c_x with N = sum_x c_x (= M for scan tables).
//   * exact conditional two-sided log10 p (§4.5) and asymptotic chi^2_1 log10 p (§4.6).
//   * histogram binning (582 bins: 480 linear bins over [-12, 12) in steps of 0.05, 50
//     tail bins per side out to |v| = 65536, plus under/overflow; see hist_bin).
#pragma once

#include <cstdint>
#include <string>

namespace hgsse {

enum class Metric : int { g2 = 0, coinfo = 1, parity = 2 };

Metric parse_metric(const std::string& name);    // throws std::invalid_argument
const char* metric_name(Metric m) noexcept;

struct G2Result {
  double g2 = 0.0;
  double delta = 0.0;
  double z = 0.0;
  bool unidentifiable = false;
};

// All table functions take the 2^k cells (int64, cell index bit j = value at site j), k in
// [1, 6] (g2 / exact p need k >= 1; scans use 2..6).
G2Result g2(const std::int64_t* cells, int k);
double coinfo(const std::int64_t* cells, int k);
double parity(const std::int64_t* cells, int k);
// Parity from the XOR form: S = M - 2 * popcount(XOR of columns); returns S / M computed
// exactly as parity(table) does for a table of total M (bit-identical).
inline double parity_from_xor(std::int64_t xor_pop, std::int64_t M) noexcept {
  return static_cast<double>(M - 2 * xor_pop) / static_cast<double>(M);
}
// The literal XOR-popcount form 1 - 2 popcount / M of reference.parity_xor (may differ from
// parity(table) in the last bit; the scan uses parity_from_xor).
inline double parity_xor_form(std::int64_t xor_pop, std::int64_t M) noexcept {
  return 1.0 - 2.0 * static_cast<double>(xor_pop) / static_cast<double>(M);
}
double exact_log10_p(const std::int64_t* cells, int k);
double asymptotic_log10_p(double g2_value);

// Natural log used by g2 (fdlibm algorithm, < 1 ulp from the correctly rounded value; the
// same result whether or not the compiler vectorises it).
double log_fast(double x) noexcept;
// The same log for n doubles (as used inside g2; M6 stratified solver).
void log_n(const double* in, double* out, int n) noexcept;

// n * log2(n) for integer n >= 0 (0 for n <= 1), served from a lookup table for small n.
// The table entries are computed with the same expression, so results do not depend on
// whether the table is used.
double nlog2n(std::int64_t n) noexcept;

// Mathematical upper bounds on g2(cells).g2 used by the scan only to skip candidates that
// provably cannot enter the top-K (they never change a reported value). Both are 2 D(c||q)
// for an explicit positive table q with no k-way interaction (see stats.cpp):
//   g2_upper_bound          no libm log for counts < 2^16 (q = tilt of c);
//   g2_upper_bound_refined  2^k logs (q = tilt of one Newton step towards the MLE); tight.
// Return +inf when no bound is available.
double g2_upper_bound(const std::int64_t* cells, int k) noexcept;
double g2_upper_bound_refined(const std::int64_t* cells, int k) noexcept;

// Histogram (spec §6, §12; reference.hist_bin is the executable definition).
// Bins in ascending order of v:
//   0                         v <= -65536 (underflow) or NaN
//   1 .. 50                   negative tail: |v| in [e_j, e_{j+1}), bin 50 - j
//   51 .. 530                 linear: -12 + 0.05 i <= v < -12 + 0.05 (i + 1), bin 51 + i,
//                             i = floor((v + 12.0) * 20.0) in double (as before M7.1)
//   531 .. 580                positive tail: v in [e_j, e_{j+1}), bin 531 + j
//   581                       v >= 65536 (overflow)
// Tail edges e_j (j = 0..50): 12, 14, then n * 2^p for p = 2..13 and n = 4..7, ending at
// e_50 = 2^16 = 65536 (12, 14, 16, 20, 24, 28, 32, 40, ...). The tail index is read from
// the IEEE bits of |v| (binary exponent E and the top two mantissa bits t):
// j = 4 E + t - 14, so binning uses no libm call and is exact on every device.
inline constexpr int kHistInner = 480;
inline constexpr int kHistTail = 50;
inline constexpr int kHistBins = kHistInner + 2 * kHistTail + 2;  // 582
inline constexpr double kHistLinearMax = 12.0;
inline constexpr double kHistTailMax = 65536.0;
int hist_bin(double v) noexcept;

// Scan score and histogram value of a table: g2 -> (g2, z); coinfo -> (|I|, |I|);
// parity -> (|w|, |w|).
struct Score {
  double score = 0.0;
  double hist_value = 0.0;
};
Score metric_score(Metric m, const std::int64_t* cells, int k);

}  // namespace hgsse
