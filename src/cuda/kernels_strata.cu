// Sample-strata scan kernels (M6, spec §15): launch_strata() is called by launch_scan() when
// Params::ss_n > 0. Kept in their own translation unit so that the unstratified kernels
// (kernels.cu) are compiled exactly as before; the shared helpers are in device_common.cuh.
// See kernels.cu for the unstratified screen and histogram, scan_cuda.cpp for the host side.

#include <cuda_runtime.h>

#include <cstdint>

#include "cuda/device_common.cuh"
#include "cuda/kernels.hpp"

namespace hgsse {
namespace cudak {
namespace {


// Cheap certified bound of one stratum's G2 (exactly g2_cheap's value) plus the sign class of
// its null fit delta_h(0): +1 / -1 when certain, 0 when the float evidence cannot decide.
// Sign: f is decreasing on (lo, hi) with root delta(0), so sign(delta(0)) = sign(f(0)) when
// 0 is inside the interval (no zero cell), f(0) = sum_x s_x ln c_x. A zero +cell puts hi = 0
// (delta(0) < 0), a zero -cell lo = 0 (delta(0) > 0). |f0' - f0| <= N (N + 6) u Lm for the
// float sum of __logf values (g2_cheap's lambda error times N); we require a margin of
// (N^2 + 8N + 16) u Lm before trusting the sign.
template <int K>
__device__ float strat_cheap(const int* c, float eps_abs, int* sgn) {
  constexpr int N = 1 << K;
  float f0 = 0.0f, S = 0.0f, Lm = 1.0f;
  int mp = c[N - 1], mn = c[N - 2];
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float cp = c[x] > 0 ? static_cast<float>(c[x]) : 0.5f;
    const float l = __logf(cp);
    f0 += spos<K>(x) ? l : -l;
    S += rcp_approx<K>(cp);
    Lm = fmaxf(Lm, fabsf(l));
    if (spos<K>(x)) mp = min(mp, c[x]);
    else mn = min(mn, c[x]);
  }
  if (mp == 0) {
    *sgn = -1;
  } else if (mn == 0) {
    *sgn = 1;
  } else {
    const float err = static_cast<float>(N * N + 8 * N + 16) * kU * Lm;
    *sgn = f0 > err ? 1 : (f0 < -err ? -1 : 0);
  }
  // From here on exactly g2_cheap (same base table, same error bound).
  const float d = f0 / S;
  const float lam = (f0 - d * S) * (1.0f / static_cast<float>(N));
  const float dlam = static_cast<float>(3 * N + 16) * kU * Lm;
  float D = 0.0f, E = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float cp = c[x] > 0 ? static_cast<float>(c[x]) : 0.5f;
    const float dr = d * rcp_approx<K>(cp);
    const float t = spos<K>(x) ? dr + lam : -(dr + lam);
    const float dt = dlam + 2.0f * kU * fabsf(t);
    if (c[x] == 0) {
      const float q = 0.5f * __expf(-t);
      D += q;
      E += q * (dt + (4.0f + 2.0f * fabsf(t)) * kU);
    } else {
      const float ph = phi(-t);
      D += cp * ph;
      E += cp * (fabsf(ph - t) * dt + dt * dt);
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  const float U = 2.0f * (D + 2.0f * E) * (1.0f + 1e-6f) + eps_abs;
  return (U == U && U < 3.0e38f) ? U : __int_as_float(0x7f800000);
}

// Root of f(delta) = theta on (lo, hi) = (-mn, mp) for an identifiable table, in g2_hist's
// representation: near_pos says which end the root is nearer (the caller decides it from
// f(midpoint) > theta), cn = mp (near +) or mn (near -) and e = the distance of delta from
// that end (delta = cn - e or e - cn), u = ln e. With F as in g2_hist (decreasing in e),
// f = theta  <=>  F(e) = tau, tau = -theta (near +) or theta (near -). Phase 1 is g2_hist's
// bracketed Newton in u with the cheap F (from e, u when warm, i.e. the previous root of the
// same side, else from g2_hist's start); `accurate` adds g2_hist's two Newton steps in e
// with the accurate F. I = sum_x 1 / m_x at (about) the root (the outer solve's derivative).
template <int K>
__device__ void root_theta(const int* c, int mp, int mn, bool near_pos, float theta, bool warm,
                           bool accurate, float& e, float& u, float& I) {
  const int cn = near_pos ? mp : mn;
  const float half = 0.5f * static_cast<float>(mp + mn);
  const float tau = near_pos ? -theta : theta;
  float ua = -2000.0f, ub = logf(half);
  if (!warm || !(e > 0.0f && e <= half)) {
    e = (cn > 0 && static_cast<float>(cn) < half) ? static_cast<float>(cn) : half;
    u = logf(e);
  }
  float S = 0.0f;
  int n0 = 0;
  for (int it = 0; it < 64; ++it) {
    const float F = hist_F_fast<K>(c, near_pos, cn, e, u, &S, &n0) - tau;
    if (F == 0.0f) break;
    if (F > 0.0f) ua = u;
    else ub = u;
    const float st = F / (S + static_cast<float>(n0));
    // (Unlike g2_hist, u stays authoritative: e = exp(u) exactly as hist_F_fast assumes for
    // the cells with A = 0, so a root found here is a root of the cheap F even without the
    // accurate steps, which the outer iteration skips.)
    if (fabsf(st) <= 0.25f) {
      u += st;
      e = expf(u);
      if (fabsf(st) <= 1e-4f) break;
      continue;
    }
    float un = u + st;
    if (!(ua < un && un < ub)) un = 0.5f * (ua + ub);
    if (fabsf(un - u) <= 1e-4f * fmaxf(1.0f, fabsf(u))) {
      u = un;
      e = expf(u);
      break;
    }
    u = un;
    e = expf(u);
  }
  if (accurate) {
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
      if (!(e > 1e-20f)) break;
      const float F = hist_F<K>(c, near_pos, cn, e, u, &S, &n0) - tau;
      const float st = F / (S + static_cast<float>(n0));
      if (!(fabsf(st) <= 0.25f)) break;
      e += e * st;
      u = logf(e);
    }
  }
  I = (S + static_cast<float>(n0)) / e;
}

// G' of g2_hist (the deviance 2 D(c || m) in the phi form) at a null root (near_pos, cn, e, u).
template <int K>
__device__ float null_deviance(const int* c, bool near_pos, int cn, float e, float u) {
  constexpr int N = 1 << K;
  const float dn = static_cast<float>(cn) - e;
  float G = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const bool near = spos<K>(x) == near_pos;
    const int A = near ? c[x] - cn : c[x] + cn;
    const float m = near ? static_cast<float>(A) + e : static_cast<float>(A) - e;
    if (c[x] == 0) {
      G += m;
    } else {
      float t;
      if (near && A == 0 && !(e > 1e-20f)) t = logf(static_cast<float>(c[x])) - u;
      else t = log_ratio(static_cast<float>(c[x]), m, near ? dn : -dn);
      G += static_cast<float>(c[x]) * phi(-t);
    }
  }
  return 2.0f * G;
}

// f(midpoint of (lo, hi)) - g2_hist's side test (root above the midpoint iff f(mid) > target).
template <int K>
__device__ __forceinline__ float f_mid(const int* c, int mp, int mn) {
  constexpr int N = 1 << K;
  const float half = 0.5f * static_cast<float>(mp + mn);
  float fm = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float l = logf(static_cast<float>(c[x] - (spos<K>(x) ? mp : mn)) + half);
    fm += spos<K>(x) ? l : -l;
  }
  return fm;
}

template <int K>
__device__ __forceinline__ void min_classes(const int* c, int& mp, int& mn) {
  constexpr int N = 1 << K;
  mp = 0x7fffffff;
  mn = 0x7fffffff;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    if (spos<K>(x)) mp = min(mp, c[x]);
    else mn = min(mn, c[x]);
  }
}

// hgsse::StratSolver::solve (core/strata.cpp) replicated in double on the device (the same
// algorithm, starts, tolerances and forms; CUDA's log instead of fdlibm's), for the rare
// candidates where the CPU's absolute solver tolerance, not the true root, sets the CPU's
// value (see strat_hist_z). n >= 2 identifiable tables T[i * 2^K + x]. Returns the signed z.
template <int K>
__device__ __noinline__ double strat_double(const int* T, int n) {
  constexpr int N = 1 << K;
  double lo[kMaxHistStrata], hi[kMaxHistStrata], d0[kMaxHistStrata], tobs[kMaxHistStrata],
      guess[kMaxHistStrata], inv[kMaxHistStrata];
  double g2_sum = 0.0;
  bool all_lo0 = true, all_hi0 = true;
  double A = __longlong_as_double(0x7ff0000000000000LL), B = -A;
  const double kInf = A;
  for (int i = 0; i < n; ++i) {
    const int* c = T + i * N;
    int mp, mn;
    min_classes<K>(c, mp, mn);
    lo[i] = -static_cast<double>(mn);
    hi[i] = static_cast<double>(mp);
    double dd, GG;
    int cc[N];
#pragma unroll
    for (int x = 0; x < N; ++x) cc[x] = c[x];
    g2_double<K>(cc, &dd, &GG);
    d0[i] = dd;
    g2_sum += GG;
    if (mn == 0) {
      tobs[i] = kInf;
    } else if (mp == 0) {
      tobs[i] = -kInf;
    } else {
      double t = 0.0;
      for (int x = 0; x < N; ++x) t += spos<K>(x) ? log(static_cast<double>(c[x])) : -log(static_cast<double>(c[x]));
      tobs[i] = t;
    }
    all_lo0 = all_lo0 && mn == 0;
    all_hi0 = all_hi0 && mp == 0;
    A = fmin(A, tobs[i]);
    B = fmax(B, tobs[i]);
  }
  if (all_lo0 || all_hi0) return copysign(sqrt(g2_sum), all_lo0 ? 1.0 : -1.0);
  // solve_target of core/strata.cpp: root of f(d) = theta on (lo, hi), warm guess.
  auto solve_target = [&](const int* c, double l, double h, double theta, bool has_guess,
                          double gs) -> double {
    const double width = h - l;
    const double tol = 1e-12 * width;
    double a = l, b = h;
    double d;
    if (has_guess && l < gs && gs < h) d = gs;
    else d = (l < 0.0 && 0.0 < h) ? 0.0 : 0.5 * (l + h);
    for (int it = 0; it < 200; ++it) {
      double f = 0.0, fp = 0.0;
      for (int x = 0; x < N; ++x) {
        const double m = spos<K>(x) ? static_cast<double>(c[x]) - d : static_cast<double>(c[x]) + d;
        f += spos<K>(x) ? log(m) : -log(m);
        fp -= 1.0 / m;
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
      if (fabs(step) <= tol || (b - a) <= tol) return d_new;
      d = d_new;
    }
    return d;
  };
  auto inv_sum = [&](const int* c, double d) -> double {
    double v = 0.0;
    for (int x = 0; x < N; ++x)
      v += 1.0 / (spos<K>(x) ? static_cast<double>(c[x]) - d : static_cast<double>(c[x]) + d);
    return v;
  };
  double theta;
  if (A == B) {
    theta = A;
  } else {
    double wsum = 0.0, wt = 0.0;
    bool any_fin = false;
    for (int i = 0; i < n; ++i) {
      if (!isfinite(tobs[i])) continue;
      const int* c = T + i * N;
      double iv = 0.0;
      for (int x = 0; x < N; ++x) iv += 1.0 / static_cast<double>(c[x]);
      const double w = 1.0 / iv;
      wsum += w;
      wt += w * tobs[i];
      any_fin = true;
    }
    theta = any_fin ? wt / wsum : 0.0;
    if (isfinite(A) && isfinite(B)) theta = fmin(fmax(theta, A), B);
    if (!(A <= theta && theta <= B)) theta = isfinite(A) ? A : B;
    double a = A, b = B;
    for (int i = 0; i < n; ++i) guess[i] = d0[i];
    for (int it = 0; it < 200; ++it) {
      double Ssum = 0.0, Sp = 0.0;
      for (int i = 0; i < n; ++i) {
        const int* c = T + i * N;
        const double dh = solve_target(c, lo[i], hi[i], theta, true, guess[i]);
        guess[i] = dh;
        Ssum += dh;
        inv[i] = inv_sum(c, dh);
        Sp -= 1.0 / inv[i];
      }
      if (Ssum == 0.0) break;
      if (Ssum > 0.0) a = theta;
      else b = theta;
      double step = Ssum / Sp;
      double th_new = theta - step;
      if (!(a < th_new && th_new < b)) {
        if (isfinite(a) && isfinite(b)) th_new = 0.5 * (a + b);
        else if (isfinite(a)) th_new = a + fmax(1.0, fabs(a));
        else th_new = b - fmax(1.0, fabs(b));
        step = theta - th_new;
      }
      const double tol = 1e-12 * fmax(1.0, fabs(theta));
      if (fabs(step) <= tol || (b - a) <= tol) {
        theta = th_new;
        break;
      }
      for (int i = 0; i < n; ++i) guess[i] -= (th_new - theta) / inv[i];
      theta = th_new;
    }
  }
  // dev2 of core/strata.cpp: 2 sum [a ln(a / b) - a + b], a = 0 cells contribute b.
  double com = 0.0;
  for (int i = 0; i < n; ++i) {
    const int* c = T + i * N;
    const double dh = (A == B) ? 0.0 : solve_target(c, lo[i], hi[i], theta, false, 0.0);
    double sum = 0.0;
    for (int x = 0; x < N; ++x) {
      const double sx = spos<K>(x) ? 1.0 : -1.0;
      const double cx = static_cast<double>(c[x]);
      const double m1 = cx - dh * sx, m0 = cx - d0[i] * sx;
      sum += m1 > 0.0 ? m1 * log(m1 / m0) - m1 + m0 : m0;
    }
    com += 2.0 * sum;
  }
  com = fmax(0.0, com);
  return theta != 0.0 ? copysign(sqrt(com), theta) : 0.0;
}

// Signed common z of a candidate (histogram value; spec §15.1, hgsse::StratSolver) from the
// n >= 2 informative tables T[i * 2^K + x], in float. The CPU's definition, case by case:
//   all informative strata separated the same way (every lo = 0, or every hi = 0):
//     z = +-sqrt(g2_sum);
//   all observed contrasts equal (A == B): theta = A, z = sign(theta) sqrt(g2_sum);
//   otherwise theta_hat solves sum_h delta_h(theta) = 0 (outer bracketed Newton as the CPU's,
//     derivative -sum_h 1 / I_h), each delta_h(theta) by root_theta (g2_hist's accurate
//     representation of a root next to an interval end), and
//       g2_common = sum_h [2 D(m1_h || m0_h) + 2 theta delta1_h]
//     (= g2_sum - g2_het exactly: per stratum D(c||m0) = D(c||m1) + D(m1||m0) + delta1 theta,
//     because c - m1 = delta1 s and sum_x s ln(m1 / m0) = f(delta1) - f(delta0) = theta).
//     At theta_hat the correction sums to 0; unlike the CPU's sum of 2 D(m1 || m0), this
//     form is stationary in each delta1_h and in theta (it is the profile deviance), so the
//     float solver errors enter only at second order. The D terms are summed in the phi form
//     m1 phi(ln(m0 / m1)) with ln(m0 / m1) from the exact difference m0 - m1 = (delta1 -
//     delta0) s (log1p near 1), i.e. without cancellation.
// G2_h (and m0_h) come from g2_hist's null solve. Returns NaN when the float solve is not to
// be trusted (a null fit with a non-empty cell whose fitted value is tiny, where the CPU's
// absolute tolerance sets its value, as in g2_hist; or a fitted value below 1e-20): the
// caller then uses strat_double.
template <int K>
__device__ float strat_hist_z(const int* T, int n) {
  constexpr int N = 1 << K;
  float e0[kMaxHistStrata], u0[kMaxHistStrata], e1[kMaxHistStrata], u1[kMaxHistStrata],
      tobs[kMaxHistStrata], fmid[kMaxHistStrata];
  unsigned long long side0 = 0, side1 = 0;  // bit i: near end is + (hi)
  const float kNaN = __int_as_float(0x7fffffff);
  const float kInf = __int_as_float(0x7f800000);
  float g2_sum = 0.0f;
  bool all_lo0 = true, all_hi0 = true;
  float A = kInf, B = -kInf;
  float wsum = 0.0f, wt = 0.0f;
  bool any_fin = false;
  for (int i = 0; i < n; ++i) {
    const int* c = T + i * N;
    int mp, mn;
    min_classes<K>(c, mp, mn);
    const float fm = f_mid<K>(c, mp, mn);
    fmid[i] = fm;
    const bool np = fm > 0.0f;
    float e = 0.0f, u = 0.0f, I;
    root_theta<K>(c, mp, mn, np, 0.0f, false, true, e, u, I);
    const int cn = np ? mp : mn;
    if (!(e > 1e-20f) || (cn > 0 && e < 1e-6f * static_cast<float>(cn) * static_cast<float>(mp + mn)))
      return kNaN;
    e0[i] = e;
    u0[i] = u;
    if (np) side0 |= 1ULL << i;
    g2_sum += null_deviance<K>(c, np, cn, e, u);
    float t;
    if (mn == 0) {
      t = kInf;
    } else if (mp == 0) {
      t = -kInf;
    } else {
      t = 0.0f;
      float iv = 0.0f;
#pragma unroll
      for (int x = 0; x < N; ++x) {
        const float l = logf(static_cast<float>(c[x]));
        t += spos<K>(x) ? l : -l;
        iv += 1.0f / static_cast<float>(c[x]);
      }
      const float w = 1.0f / iv;
      wsum += w;
      wt += w * t;
      any_fin = true;
    }
    tobs[i] = t;
    all_lo0 = all_lo0 && mn == 0;
    all_hi0 = all_hi0 && mp == 0;
    A = fminf(A, t);
    B = fmaxf(B, t);
  }
  if (all_lo0 || all_hi0) return copysignf(sqrtf(fmaxf(g2_sum, 0.0f)), all_lo0 ? 1.0f : -1.0f);
  if (A == B) return A != 0.0f ? copysignf(sqrtf(fmaxf(g2_sum, 0.0f)), A) : 0.0f;

  // Outer solve (StratSolver::finish's iteration in float).
  float theta = any_fin ? wt / wsum : 0.0f;
  if (isfinite(A) && isfinite(B)) theta = fminf(fmaxf(theta, A), B);
  if (!(A <= theta && theta <= B)) theta = isfinite(A) ? A : B;
  float a = A, b = B;
  for (int it = 0; it < 100; ++it) {
    float Phi = 0.0f, Phip = 0.0f;
    for (int i = 0; i < n; ++i) {
      const int* c = T + i * N;
      int mp, mn;
      min_classes<K>(c, mp, mn);
      const bool np = fmid[i] > theta;
      const bool warm = it > 0 && (((side1 >> i) & 1ULL) != 0) == np;
      float e = e1[i], u = u1[i], I;
      if (!warm) {
        // Same side as the null root: start there.
        if ((((side0 >> i) & 1ULL) != 0) == np) {
          e = e0[i];
          u = u0[i];
        } else {
          e = 0.0f;
        }
      }
      root_theta<K>(c, mp, mn, np, theta, true, false, e, u, I);
      e1[i] = e;
      u1[i] = u;
      side1 = np ? (side1 | (1ULL << i)) : (side1 & ~(1ULL << i));
      const int cn = np ? mp : mn;
      Phi += np ? static_cast<float>(cn) - e : e - static_cast<float>(cn);
      Phip -= 1.0f / I;
    }
    if (Phi == 0.0f) break;
    if (Phi > 0.0f) a = theta;
    else b = theta;
    float th_new = theta - Phi / Phip;
    if (!(a < th_new && th_new < b)) {
      if (isfinite(a) && isfinite(b)) th_new = 0.5f * (a + b);
      else if (isfinite(a)) th_new = a + fmaxf(1.0f, fabsf(a));
      else th_new = b - fmaxf(1.0f, fabsf(b));
    }
    const float tol = 2e-6f * fmaxf(1.0f, fabsf(theta));
    const bool done = fabsf(th_new - theta) <= tol || (b - a) <= tol;
    theta = th_new;
    if (done) break;
  }

  // Final fits at theta (accurate roots) and the profile deviance.
  float com = 0.0f, dsum = 0.0f;
  for (int i = 0; i < n; ++i) {
    const int* c = T + i * N;
    int mp, mn;
    min_classes<K>(c, mp, mn);
    const bool np = fmid[i] > theta;
    const bool np0 = ((side0 >> i) & 1ULL) != 0;
    const bool warm = (((side1 >> i) & 1ULL) != 0) == np;
    float e = warm ? e1[i] : (np0 == np ? e0[i] : 0.0f);
    float u = warm ? u1[i] : u0[i];
    float I;
    root_theta<K>(c, mp, mn, np, theta, true, true, e, u, I);
    if (!(e > 1e-20f)) return kNaN;
    const int cn1 = np ? mp : mn, cn0 = np0 ? mp : mn;
    const float ez = e0[i];
    const float d1 = np ? static_cast<float>(cn1) - e : e - static_cast<float>(cn1);
    const float d0 = np0 ? static_cast<float>(cn0) - ez : ez - static_cast<float>(cn0);
    // delta1 - delta0 without cancellation when both roots sit next to the same end.
    const float dd = (np == np0) ? (np ? ez - e : e - ez) : d1 - d0;
    dsum += d1;
    float D = 0.0f;
#pragma unroll
    for (int x = 0; x < N; ++x) {
      const bool near1 = spos<K>(x) == np, near0 = spos<K>(x) == np0;
      const float m1 = near1 ? static_cast<float>(c[x] - cn1) + e : static_cast<float>(c[x] + cn1) - e;
      const float m0 = near0 ? static_cast<float>(c[x] - cn0) + ez : static_cast<float>(c[x] + cn0) - ez;
      const float diff = spos<K>(x) ? dd : -dd;  // m0 - m1 = (delta1 - delta0) s
      const float t = log_ratio(m0, m1, diff);   // ln(m0 / m1)
      D += t > 80.0f ? (m0 - m1) - m1 * t : m1 * phi(t);
    }
    com += D;
  }
  const float g2c = fmaxf(0.0f, 2.0f * com + 2.0f * theta * dsum);
  return theta != 0.0f ? copysignf(sqrtf(g2c), theta) : 0.0f;
}

// Stage-2 screen state of one candidate (see SCREEN CONSERVATIVENESS below): refined per-
// stratum bounds U_h and certified intervals [alo_h, ahi_h] of the slopes 2 delta_h(0).
struct Stage2 {
  float usum = 0.0f;       // sum of U_h (sum score)
  int m = 0;               // strata stored (informative)
  float U[kMaxHistStrata], alo[kMaxHistStrata], ahi[kMaxHistStrata];
};

// Refined certified bound of one identifiable table and a certified interval for 2 delta(0).
// U: g2_refined's tilt bound (float Newton delta', base table b = c - delta' s). Interval:
// with r >= |f(delta')| (f(delta') = sum_x s_x ln b_x = N lambda', |error| <= N dlam, dlam =
// (N + 8) u Lm as in tilt_bound) and I_lo <= I = sum_x 1 / b_x, let rho = 2 r / I_lo. If
// rho < min_x b_x, every point xi within rho of delta' has fitted cells b_x -+ (xi - delta')
// in (0, 2 b_x], so |f'(xi)| = sum 1 / m_x(xi) >= I / 2 and, f being decreasing,
// f(delta' + rho) <= f(delta') - rho I / 2 <= 0 <= f(delta' - rho): the root delta(0) lies in
// [delta' - rho, delta' + rho]. Otherwise (or if no valid b) the feasible interval (lo, hi) is
// used. U = +inf if no valid base table.
template <int K>
__device__ void strat_refined(const int* c, float eps_abs, float& U, float& alo, float& ahi) {
  constexpr int N = 1 << K;
  float cf[N];
  float lo_min = 3.0e38f, hi_min = 3.0e38f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    cf[x] = static_cast<float>(c[x]);
    if (spos<K>(x)) hi_min = fminf(hi_min, cf[x]);
    else lo_min = fminf(lo_min, cf[x]);
  }
  const float lo = -lo_min, hi = hi_min;
  alo = 2.0f * lo;
  ahi = 2.0f * hi;
  float a = lo, bb = hi;
  float d = (lo < 0.0f && 0.0f < hi) ? 0.0f : 0.5f * (lo + hi);
  const float width = hi - lo;
  for (int it = 0; it < 16; ++it) {
    float f = 0.0f, fp = 0.0f;
#pragma unroll
    for (int x = 0; x < N; ++x) {
      const float m = spos<K>(x) ? cf[x] - d : cf[x] + d;
      const float l = __logf(m);
      f += spos<K>(x) ? l : -l;
      fp -= __frcp_rn(m);
    }
    if (f == 0.0f) break;
    if (f > 0.0f) a = d;
    else bb = d;
    float dn = d - f / fp;
    if (!(a < dn && dn < bb)) dn = 0.5f * (a + bb);
    const float step = fabsf(dn - d);
    d = dn;
    if (step <= 1e-6f * width) break;
  }
  float b[N], lb[N], lc[N];
  float Lm = 1.0f, bmin = 3.0e38f, I = 0.0f, fd = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    b[x] = spos<K>(x) ? cf[x] - d : cf[x] + d;
    if (!(b[x] > 0.0f)) {
      U = __int_as_float(0x7f800000);
      return;
    }
    lb[x] = logf(b[x]);
    lc[x] = c[x] > 0 ? logf(cf[x]) : 0.0f;
    Lm = fmaxf(Lm, fmaxf(fabsf(lb[x]), fabsf(lc[x])));
    bmin = fminf(bmin, b[x]);
    I += 1.0f / b[x];
    fd += spos<K>(x) ? lb[x] : -lb[x];
  }
  float D;
  U = tilt_bound<K>(c, b, lb, lc, Lm, eps_abs, &D);
  const float r = fabsf(fd) + static_cast<float>(N * (N + 8)) * kU * Lm * 1.01f;
  const float I_lo = I * (1.0f - static_cast<float>(4 * N + 8) * kU);
  const float rho = 2.0f * r / I_lo * (1.0f + 1e-5f);
  if (rho < bmin) {
    // (outward slack for the rounding of d -+ rho)
    const float sl = 4.0f * kU * (fabsf(d) + rho);
    alo = fmaxf(alo, 2.0f * (d - rho - sl));
    ahi = fminf(ahi, 2.0f * (d + rho + sl));
  }
}

template <int K>
__device__ __forceinline__ void stage2_add(const int* c, float eps_abs, Stage2& s) {
  float U, alo, ahi;
  strat_refined<K>(c, eps_abs, U, alo, ahi);
  s.usum += U;
  if (s.m < kMaxHistStrata) {
    s.U[s.m] = U;
    s.alo[s.m] = alo;
    s.ahi[s.m] = ahi;
  }
  ++s.m;
}

// Upper bound on sup_{theta >= 0} F(theta), F = sum_h min(U_h, b_h theta) (b = ahi; theta <= 0
// is the same with b = -alo): F is concave piecewise linear with F(0) = 0, so its sup is 0 or
// F at a breakpoint theta_j = U_j / b_j (b_j > 0). The computed theta_j' is within 2^-24
// relative of theta_j, and on [theta_j' (1 - 2u), theta_j' (1 + 2u)] the terms with b_h > 0 are
// nondecreasing and the others nonincreasing in theta, so evaluating the former at the upper
// and the latter at the lower end bounds F(theta_j) from above. Positive and negative parts
// are summed separately and rounded outwards (relative 1e-4 >> (m + 2) 2^-24, m <= 64).
__device__ __forceinline__ float concavity_side(const Stage2& s, bool pos) {
  float best = 0.0f;
  for (int j = 0; j < s.m; ++j) {
    const float bj = pos ? s.ahi[j] : -s.alo[j];
    if (!(bj > 0.0f)) continue;
    const float th = s.U[j] / bj;
    if (!(th < 1.0e38f)) return __int_as_float(0x7f800000);
    const float th_up = th * (1.0f + 2.0f * kU), th_dn = th * (1.0f - 2.0f * kU);
    float P = 0.0f, Ng = 0.0f;
    for (int h = 0; h < s.m; ++h) {
      const float bh = pos ? s.ahi[h] : -s.alo[h];
      if (bh > 0.0f) P += fminf(s.U[h], bh * th_up);
      else Ng -= bh * th_dn;
    }
    best = fmaxf(best, P * (1.0f + 1e-4f) - Ng * (1.0f - 1e-4f));
  }
  return best;
}

__device__ __forceinline__ float concavity_bound(const Stage2& s) {
  if (s.m > kMaxHistStrata) return __int_as_float(0x7f800000);  // not stored: no bound
  return fmaxf(concavity_side(s, true), concavity_side(s, false)) * (1.0f + 2e-4f);
}

// Stage-2 screen value: sum score -> sum_h U_h; common -> min(sum_h U_h, concavity bound)
// (one informative stratum: g2_common = G2_1 <= U_1). Times 1 + 2e-4 (float summation).
__device__ __forceinline__ float stage2_value(const Stage2& s, int score) {
  const float vs = s.usum * (1.0f + 2e-4f);
  if (score != 0 || s.m <= 1) return vs;
  return fminf(vs, concavity_bound(s));
}

template <int K>
struct PrefixCols {
  const unsigned int* c[K - 1];
};

// ---------------------------------------------------------------------------
// M9c: certified screen of the group contrast (CONTRAST kernels only; the other kernels
// contain none of this code). Notation: one table c (a group x stratum cell), N = 2^K,
// D(c; theta) = 2 D(c || m) minimised over the tables m with c's (K-1)-way margins and
// k-way log contrast sum_x s_x ln m_x = theta (the deviance of the cell's fit with its
// k-way term fixed at theta; D(c; 0) = G2).
//
// UPPER BOUND (primal). For any positive table q with sum_x s_x ln q_x = theta,
// 2 D(c || q) >= D(c; theta) (the minimum over a family containing q; q need not have c's
// margins). As in the g2 screen (kernels.cu header), q = b exp(-lambda s) with
// lambda = (sum_x s_x ln b_x - theta) / N for a positive base b, and 2 D(c || q) is
// evaluated in the phi form with a certified float error. Then
//   g2_het(all cells) = min_theta sum_h D(c_h; theta) <= sum_h 2 D(c_h || q_h(theta*))
// for ANY common theta* (the q_h all have log contrast theta*, so (q_h) is a point of the
// common-theta model), and g2_contrast = g2_het(all) - sum_g g2_het(g) <= g2_het(all).
//
// LOWER BOUND (dual, stratified contrasts). For the within-group model "lower-order terms
// free per cell, one k-way term shared by the group's cells" with design matrix A (log m =
// A beta), weak duality of the Poisson deviance gives, for every p >= 0 with A^T p = A^T c,
//   deviance(beta) = 2 [sum c ln c - sum c] + 2 sum (m - p ln m) >= 2 sum (c ln c - p ln p)
// (sum c ln m = sum p ln m because ln m is in the column space of A; m - p ln m >= p - p ln p
// termwise; sum p = sum c). Feasible p: p_h = c_h - u_h s with sum_{h in g} u_h = 0 (s is
// orthogonal to every lower-order margin, and the shared column sums s . p_h). Per cell,
// with p > 0,  sum_x (c ln c - p ln p) = sum_x [c ln(c/p) - c + p] + u sum_x s_x ln p_x, and
// with sum_h u_h = 0 the second terms may be written u_h (f_h - theta_g) for any common
// theta_g (f_h = sum_x s_x ln p_hx), so
//   g2_het(g) >= 2 sum_{h in g} [ sum_x c phi(ln(p/c)) (zero cells: p) + u_h (f_h - theta_g) ]
// (non-negative D terms; the product is small near the optimum). Equality at the MLE
// (u_h = delta_h(theta_hat_g)). The u_h are float roots rounded to multiples of 2^-12 for all
// but the group's last cell, whose u is minus their sum, exactly (double; |u| < 2^40); p is
// formed exactly in double and rounded to float before the logs (counted in the error).
//
// Hence  g2_contrast <= UB(all) - sum_g LB_g  with UB certified >= g2_het(all) and LB_g
// certified <= g2_het(g) (groups with one informative cell: g2_het = 0, LB = 0).
// ---------------------------------------------------------------------------

// Pass 1 of a cheap bound: f0 = sum s ln c', S = sum r_x (r_x ~ 1/c'), Lm (g2_cheap's).
template <int K>
__device__ __forceinline__ void cheap_pass1(const int* c, float& f0, float& S, float& Lm) {
  constexpr int N = 1 << K;
  f0 = 0.0f;
  S = 0.0f;
  Lm = 1.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float cp = c[x] > 0 ? static_cast<float>(c[x]) : 0.5f;
    const float l = __logf(cp);
    f0 += spos<K>(x) ? l : -l;
    S += rcp_approx<K>(cp);
    Lm = fmaxf(Lm, fabsf(l));
  }
}

// Pass 2 of g2_cheap with target theta: base ln b = ln c' - d s r (d = (f0 - theta) / S), tilt
// lambda = (f0 - theta - d S) / N. g2_cheap's error bound with Lm replaced by
// Lt = max(Lm, |theta|) and doubled (the subtraction of theta adds at most 2 u Lt to lambda).
// theta = 0 is g2_cheap's bound with a doubled error term.
template <int K>
__device__ float cheap_theta(const int* c, float f0, float S, float Lm, float theta, float eps_abs) {
  constexpr int N = 1 << K;
  const float fd = f0 - theta;
  const float Lt = fmaxf(Lm, fabsf(theta));
  const float d = fd / S;
  const float lam = (fd - d * S) * (1.0f / static_cast<float>(N));
  const float dlam = 2.0f * static_cast<float>(3 * N + 16) * kU * Lt;
  float D = 0.0f, E = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float cp = c[x] > 0 ? static_cast<float>(c[x]) : 0.5f;
    const float dr = d * rcp_approx<K>(cp);
    const float t = spos<K>(x) ? dr + lam : -(dr + lam);
    const float dt = dlam + 2.0f * kU * fabsf(t);
    if (c[x] == 0) {
      const float q = 0.5f * __expf(-t);
      D += q;
      E += q * (dt + (4.0f + 2.0f * fabsf(t)) * kU);
    } else {
      const float ph = phi(-t);
      D += cp * ph;
      E += cp * (fabsf(ph - t) * dt + dt * dt);
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  const float U = 2.0f * (D + 2.0f * E) * (1.0f + 1e-6f) + eps_abs;
  return (U == U && U < 3.0e38f) ? U : __int_as_float(0x7f800000);
}

// Bracketed float Newton for the root of sum_x s ln(c - d s) = theta on (lo, hi) (strat_refined's
// iteration with a target); returns d (any value inside the interval is acceptable: callers
// only use it to build a base table or a dual point). I = sum 1 / (c - d s) at the result.
template <int K>
__device__ float newton_theta(const float* cf, float lo, float hi, float theta) {
  constexpr int N = 1 << K;
  float a = lo, bb = hi;
  float d = (lo < 0.0f && 0.0f < hi) ? 0.0f : 0.5f * (lo + hi);
  const float width = hi - lo;
  for (int it = 0; it < 24; ++it) {
    float f = -theta, fp = 0.0f;
#pragma unroll
    for (int x = 0; x < N; ++x) {
      const float m = spos<K>(x) ? cf[x] - d : cf[x] + d;
      const float l = __logf(m);
      f += spos<K>(x) ? l : -l;
      fp -= __frcp_rn(m);
    }
    if (f == 0.0f) break;
    if (f > 0.0f) a = d;
    else bb = d;
    float dn = d - f / fp;
    if (!(a < dn && dn < bb)) dn = 0.5f * (a + bb);
    const float step = fabsf(dn - d);
    d = dn;
    if (step <= 1e-6f * width) break;
  }
  return d;
}

// Refined primal bound at target theta: base b = c - d s (d from newton_theta), tilt
// lambda = (sum s ln b - theta) / N; tilt_bound's error analysis with Lm >= |theta| and the
// subtraction of theta (<= 2 u Lm per lambda) added to dlam. +inf without a valid base.
template <int K>
__device__ float refined_theta(const int* c, float theta, float eps_abs) {
  constexpr int N = 1 << K;
  float cf[N];
  float lo_min = 3.0e38f, hi_min = 3.0e38f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    cf[x] = static_cast<float>(c[x]);
    if (spos<K>(x)) hi_min = fminf(hi_min, cf[x]);
    else lo_min = fminf(lo_min, cf[x]);
  }
  const float d = newton_theta<K>(cf, -lo_min, hi_min, theta);
  float b[N], lb[N], lc[N];
  float Lm = fmaxf(1.0f, fabsf(theta));
#pragma unroll
  for (int x = 0; x < N; ++x) {
    b[x] = spos<K>(x) ? cf[x] - d : cf[x] + d;
    if (!(b[x] > 0.0f)) return __int_as_float(0x7f800000);
    lb[x] = logf(b[x]);
    lc[x] = c[x] > 0 ? logf(cf[x]) : 0.0f;
    Lm = fmaxf(Lm, fmaxf(fabsf(lb[x]), fabsf(lc[x])));
  }
  float lam = -theta;
#pragma unroll
  for (int x = 0; x < N; ++x) lam += spos<K>(x) ? lb[x] : -lb[x];
  lam *= 1.0f / static_cast<float>(N);
  const float dlam = static_cast<float>(N + 12) * kU * Lm;
  const float dt = dlam + 16.0f * kU * Lm;
  const float ep = __expf(-lam), em = __expf(lam);
  const float dq = dlam + (4.0f + 2.0f * fabsf(lam)) * kU;
  float D = 0.0f, E = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float q = b[x] * (spos<K>(x) ? ep : em);
    if (c[x] == 0) {
      D += q;
      E += q * dq;
    } else {
      const float cx = cf[x];
      const float t = (lc[x] - lb[x]) + (spos<K>(x) ? lam : -lam);
      D += cx * phi(-t);
      E += fabsf(cx - q) * dt + cx * dt * dt;
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  const float U = 2.0f * (D + 2.0f * E) * (1.0f + 1e-6f) + eps_abs;
  return (U == U && U < 3.0e38f) ? U : __int_as_float(0x7f800000);
}

// Dual terms of one cell at the exact dual point u (see LOWER BOUND above): val ~
// sum_x [c phi(ln(p/c)) or p] + u (f - theta_g), err >= |val - exact value|. Returns false if
// some p_x <= 0 (no feasible dual point).
template <int K>
__device__ bool dual_cell(const int* c, double u, float theta_g, float& val, float& err) {
  constexpr int N = 1 << K;
  float pf[N], lp[N];
  float Lm = fmaxf(1.0f, fabsf(theta_g));
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const double pd = spos<K>(x) ? static_cast<double>(c[x]) - u : static_cast<double>(c[x]) + u;
    if (!(pd > 0.0)) return false;
    pf[x] = static_cast<float>(pd);  // relative rounding <= u
    if (!(pf[x] > 0.0f)) return false;
    lp[x] = logf(pf[x]);
    Lm = fmaxf(Lm, fabsf(lp[x]));
  }
  float D = 0.0f, E = 0.0f, f = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    f += spos<K>(x) ? lp[x] : -lp[x];
    if (c[x] == 0) {
      D += pf[x];
      E += 2.0f * kU * pf[x];
    } else {
      const float cx = static_cast<float>(c[x]);
      const float lc = logf(cx);
      Lm = fmaxf(Lm, fabsf(lc));
      const float t = lc - lp[x];  // ln(c / p): c phi(-t) = c ln(c/p) - c + p
      // |ln p' - ln p| <= u (rounding of p) + 2 u Lm (logf); |ln c' - ln c| <= 2 u Lm.
      const float dt = 8.0f * kU * Lm + 2.0f * kU * fabsf(t);
      const float ph = phi(-t);
      D += cx * ph;
      E += cx * (fabsf(ph - t) * dt + dt * dt);  // |c - p| = c |phi(-t) - t|
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  const float uf = static_cast<float>(u);
  const float fm = f - theta_g;
  const float prod = uf * fm;
  // f: N logs (3 u Lm each, incl. the rounding of p) + recursive summation (N - 1) u N Lm;
  // minus theta_g: u (|f| + |theta_g|); u rounded to float: u |u| |fm|; product: u |prod|.
  const float df = static_cast<float>(N) * 3.0f * kU * Lm + static_cast<float>((N - 1) * N) * kU * Lm +
                   kU * (fabsf(f) + fabsf(theta_g));
  E += fabsf(uf) * df * 1.01f + 3.0f * kU * fabsf(prod);
  val = D + prod;
  err = E;
  return val == val && err == err && fabsf(val) < 1e37f && err < 1e37f;
}

// Recount one cell's table for option (pc, lc) into n[]; returns false if unidentifiable.
template <int K>
__device__ __forceinline__ bool recount_cell(const StratumRange& sr, std::int64_t ncp, const PrefixCols<K>& pc,
                                             const unsigned int* lc, int* n) {
  constexpr int H = 1 << (K - 1);
  constexpr int NC = 1 << K;
  unsigned int ap[H], ao[H];
#pragma unroll
  for (int T = 0; T < H; ++T) ap[T] = ao[T] = 0;
  const int w1 = sr.w0 + sr.nw;
  for (int w = sr.w0; w < w1; ++w) {
    const std::int64_t off = static_cast<std::int64_t>(w) * ncp;
    unsigned int pm[H];
    pm[0] = 0xffffffffu;
#pragma unroll
    for (int j = 0; j < K - 1; ++j) {
      const unsigned int v = __ldg(pc.c[j] + off);
#pragma unroll
      for (int T = 0; T < (1 << j); ++T) pm[T | (1 << j)] = pm[T] & v;
    }
#pragma unroll
    for (int T = 1; T < H; ++T) ap[T] += __popc(pm[T]);
    const unsigned int v = __ldg(lc + off);
#pragma unroll
    for (int T = 0; T < H; ++T) ao[T] += __popc(pm[T] & v);
  }
  n[0] = sr.size;
#pragma unroll
  for (int T = 1; T < H; ++T) n[T] = static_cast<int>(ap[T]);
#pragma unroll
  for (int T = 0; T < H; ++T) n[H | T] = static_cast<int>(ao[T]);
#pragma unroll
  for (int j = 0; j < K; ++j)
#pragma unroll
    for (int T = 0; T < NC; ++T)
      if (!(T & (1 << j))) n[T] -= n[T | (1 << j)];
  return !unidentifiable<K>(n);
}

// append() of the CONTRAST kernels: also stores the screen value (an upper bound on the exact
// g2_contrast; 0 for untestable candidates, whose score is 0 exactly) in surv_bound, for the
// host's ordered rescoring. Debug values: v0 = screen value, v1 = bound on g2_sum, v2 = stage-1
// primal bound (>= g2_het over all cells), v3 = informative cells.
__device__ __forceinline__ void append_bound(const Params& p, std::uint64_t rank, float bound,
                                             double v1, double v2, double v3) {
  const unsigned long long idx = atomicAdd(p.counters, 1ULL);
  if (static_cast<std::int64_t>(idx) < p.capacity) {
    p.surv_rank[idx] = rank;
    if (p.surv_bound) p.surv_bound[idx] = bound;
    if (p.debug) {
      for (int x = 0; x < 64; ++x) p.surv_cells[idx * 64 + x] = -1;
      p.surv_value[idx * 4] = bound;
      p.surv_value[idx * 4 + 1] = v1;
      p.surv_value[idx * 4 + 2] = v2;
      p.surv_value[idx * 4 + 3] = v3;
    }
  }
}

constexpr int kMaxContrastLB = 64;  // cells (and group ids) for the stage-2 dual lower bound

// Stage 2 of the contrast screen for one option: pass 1 recounts every counted cell and sums
// the refined primal bounds at theta1 (the caller's inverse-variance weighted mean of the
// cells' observed log contrasts); if some group has >= 2 informative cells (stratified
// contrast) and at most kMaxContrastLB cells are informative, pass 2 recounts and subtracts
// the groups' dual lower bounds at theta_g (the weighted mean over the group's cells) with
// u_h = newton roots. Returns a certified upper bound on g2_contrast (>= 0).
template <int K>
__device__ __noinline__ float contrast_stage2(const StratumRange* ss, int ss_n, std::int64_t ncp,
                                              float eps_abs, float theta1, PrefixCols<K> pc,
                                              const unsigned int* lc) {
  constexpr int NC = 1 << K;
  float f0c[kMaxContrastLB], wc[kMaxContrastLB];
  int gc[kMaxContrastLB];
  float ub = 0.0f;
  int m = 0;
  bool lb_ok = true;
  for (int h = 0; h < ss_n; ++h) {
    int n[NC];
    if (!recount_cell<K>(ss[h], ncp, pc, lc, n)) continue;
    ub += refined_theta<K>(n, theta1, eps_abs);
    if (m < kMaxContrastLB && ss[h].group < kMaxContrastLB) {
      float f0, S, Lm;
      cheap_pass1<K>(n, f0, S, Lm);
      f0c[m] = f0;
      wc[m] = 1.0f / S;
      gc[m] = ss[h].group;
    } else {
      lb_ok = false;
    }
    ++m;
  }
  ub = ub * (1.0f + 2e-4f) + eps_abs * static_cast<float>(m);
  if (!(ub < 3.0e38f)) return __int_as_float(0x7f800000);
  if (!lb_ok || m < 3) return ub;
  // Groups with >= 2 informative cells: theta_g and the index of their last cell.
  float thg[kMaxContrastLB];
  int cnt[kMaxContrastLB], last[kMaxContrastLB];
  bool any = false;
  for (int g = 0; g < kMaxContrastLB; ++g) cnt[g] = 0;
  for (int i = 0; i < m; ++i) {
    ++cnt[gc[i]];
    last[gc[i]] = i;
  }
  for (int g = 0; g < kMaxContrastLB; ++g) {
    if (cnt[g] < 2) continue;
    float sw = 0.0f, sf = 0.0f;
    for (int i = 0; i < m; ++i)
      if (gc[i] == g) {
        sw += wc[i];
        sf += wc[i] * f0c[i];
      }
    thg[g] = sw > 0.0f ? sf / sw : 0.0f;
    if (!(thg[g] == thg[g]) || fabsf(thg[g]) > 1e30f) thg[g] = 0.0f;
    any = true;
  }
  if (!any) return ub;
  double usum[kMaxContrastLB];
  float val[kMaxContrastLB], aval[kMaxContrastLB], err[kMaxContrastLB];
  bool ok[kMaxContrastLB];
  for (int g = 0; g < kMaxContrastLB; ++g) {
    usum[g] = 0.0;
    val[g] = 0.0f;
    aval[g] = 0.0f;
    err[g] = 0.0f;
    ok[g] = cnt[g] >= 2;
  }
  int i = 0;
  for (int h = 0; h < ss_n; ++h) {
    int n[NC];
    if (!recount_cell<K>(ss[h], ncp, pc, lc, n)) continue;
    const int g = gc[i];
    if (ok[g]) {
      double u;
      if (i == last[g]) {
        u = -usum[g];
      } else {
        float cf[NC];
        float lo_min = 3.0e38f, hi_min = 3.0e38f;
#pragma unroll
        for (int x = 0; x < NC; ++x) {
          cf[x] = static_cast<float>(n[x]);
          if (spos<K>(x)) hi_min = fminf(hi_min, cf[x]);
          else lo_min = fminf(lo_min, cf[x]);
        }
        const float d = newton_theta<K>(cf, -lo_min, hi_min, thg[g]);
        u = rint(static_cast<double>(d) * 4096.0) * (1.0 / 4096.0);
        usum[g] += u;
      }
      float v, e;
      if (dual_cell<K>(n, u, thg[g], v, e)) {
        val[g] += v;
        aval[g] += fabsf(v);
        err[g] += e;
      } else {
        ok[g] = false;
      }
    }
    ++i;
  }
  float lb = 0.0f;
  for (int g = 0; g < kMaxContrastLB; ++g) {
    if (!ok[g]) continue;
    // Float sums of <= 64 terms: rounding <= 63 u sum |terms| < 1e-4 (aval + err).
    const float v = 2.0f * (val[g] - err[g] - 1e-4f * (aval[g] + err[g]));
    if (v > 0.0f) lb += v;
  }
  lb *= (1.0f - 2e-4f);
  return fmaxf(0.0f, ub - lb);
}

// Stage 2 of the top-K strata kernels: recount one option's per-stratum tables (prefix
// columns pc, last column lc) and return stage2_value. Not inlined: it runs for the stage-1
// survivors only and must not add to the registers of the counting loop.
template <int K>
__device__ __noinline__ float stage2_recount(const StratumRange* ss, int ss_n, std::int64_t ncp,
                                             float eps_abs, int score, PrefixCols<K> pc,
                                             const unsigned int* lc) {
  constexpr int H = 1 << (K - 1);
  constexpr int NC = 1 << K;
  Stage2 s2;
  for (int h = 0; h < ss_n; ++h) {
    const StratumRange sr = ss[h];
    unsigned int ap[H], ao[H];
#pragma unroll
    for (int T = 0; T < H; ++T) ap[T] = ao[T] = 0;
    const int w1 = sr.w0 + sr.nw;
    for (int w = sr.w0; w < w1; ++w) {
      const std::int64_t off = static_cast<std::int64_t>(w) * ncp;
      unsigned int pm[H];
      pm[0] = 0xffffffffu;
#pragma unroll
      for (int j = 0; j < K - 1; ++j) {
        const unsigned int v = __ldg(pc.c[j] + off);
#pragma unroll
        for (int T = 0; T < (1 << j); ++T) pm[T | (1 << j)] = pm[T] & v;
      }
#pragma unroll
      for (int T = 1; T < H; ++T) ap[T] += __popc(pm[T]);
      const unsigned int v = __ldg(lc + off);
#pragma unroll
      for (int T = 0; T < H; ++T) ao[T] += __popc(pm[T] & v);
    }
    int n[NC];
    n[0] = sr.size;
#pragma unroll
    for (int T = 1; T < H; ++T) n[T] = static_cast<int>(ap[T]);
#pragma unroll
    for (int T = 0; T < H; ++T) n[H | T] = static_cast<int>(ao[T]);
#pragma unroll
    for (int j = 0; j < K; ++j)
#pragma unroll
      for (int T = 0; T < NC; ++T)
        if (!(T & (1 << j))) n[T] -= n[T | (1 << j)];
    if (!unidentifiable<K>(n)) stage2_add<K>(n, eps_abs, s2);
  }
  return stage2_value(s2, score);
}

// Stage 2 of the histogram strata kernels, from the informative tables already in local memory.
template <int K>
__device__ __noinline__ float stage2_tables(const int* T, int n, float eps_abs, int score) {
  constexpr int NC = 1 << K;
  Stage2 s2;
  for (int i = 0; i < n; ++i) stage2_add<K>(T + i * NC, eps_abs, s2);
  return stage2_value(s2, score);
}

// Sample-strata scan kernel (g2; spec §15). Work decomposition, enumeration, validity and
// rank bookkeeping as scan_kernel. Per work item the strata are visited in turn: for stratum h
// the 2^(k-1) prefix monomials and the R options' monomials are popcounted over its word range
// only (the matrix is stratum-sorted and zero-padded, so no masks), giving each option's
// table of stratum h (n[0] = stratum size); the table is consumed before the next stratum
// (registers as in scan_kernel; tables are kept, in local memory, only by the histogram
// kernels, R = 1). Uninformative strata (unidentifiable tables; strata below
// min_stratum_size are not passed at all) contribute nothing; a candidate with no informative
// stratum scores 0 exactly (and is counted in counters[3], as on the CPU).
//
// SCREEN CONSERVATIVENESS (sample strata). U_h = the cheap certified bound of g2_cheap on
// stratum h's G2_h (U_h >= the CPU's double G2_h; see the g2 bullet of kernels.cu's header).
//  * common score (g2_common): each stratum's profile deviance P_h(theta) is concave with
//    P_h(0) = 0, P_h'(0) = 2 delta_h(0) and maximum G2_h (core/strata.hpp), and
//    g2_common = sup_theta sum_h P_h(theta). For theta > 0 a stratum with delta_h(0) < 0 has
//    P_h(theta) <= P_h'(0) theta < 0 and any stratum has P_h <= G2_h, so
//      g2_common <= max(sum_{delta_h(0) >= 0} G2_h, sum_{delta_h(0) <= 0} G2_h)
//                <= max(U+, U-) <= g2_sum,
//    U+- = sum of U_h over strata whose sign class is +- or undecided (strat_cheap). This is
//    the CPU's concavity bound with the negative slopes dropped; it needs only the sign of
//    each delta_h(0), which is decided exactly (zero cells) or from f(0) with a certified
//    float error (strat_cheap); undecided strata count on both sides.
//  * sum score (-log10 SF_chi2(g2_sum; n)), n = number of informative strata: n is an exact
//    integer property of the tables, computed identically here and on the CPU. For fixed n
//    the score is increasing in g2_sum, so with U = sum_h U_h >= g2_sum the candidate can
//    reach the threshold only if U >= x_n = inf{x : score(x, n) >= thr (1 - margin)}; the host
//    computes x_n per launch (bisection on the CPU's chi2_log10_sf, rounded down to float)
//    for n = 0..ss_n (ss_sum_thr). (The score also decreases in n for fixed g2_sum, as
//    SF_chi2_n(x) increases with n, so any upper bound on n would be valid; the exact n is the
//    tightest.)
//  Both sums of non-negative float terms carry a relative rounding error <= (n - 1) 2^-24
//  < 6.2e-5 for n <= 1024; the screen value is multiplied by (1 + 2e-4).
//  STAGE 2 (candidates that pass stage 1 in mode Threshold, every candidate with debug): the
//  candidate's informative tables (recounted by stage2_recount in the top-K kernels, from
//  local memory in the histogram kernels) give refined bounds U'_h (g2_refined's tilt bound,
//  tight to second order) and certified intervals [alo_h, ahi_h] for the slopes 2 delta_h(0)
//  (strat_refined: residual of the float Newton root over a lower bound on |f'|). Then
//    sum score:    g2_sum <= sum_h U'_h;
//    common score: g2_common <= max(sup_{theta>=0} sum_h min(U'_h, ahi_h theta),
//                                   sup_{theta<=0} sum_h min(U'_h, alo_h theta))
//      (the CPU's concavity bound, StratSolver::common_bound, with each tangent slope replaced
//      by the end of its interval that is larger on that side of 0: min(G, a theta) is
//      nondecreasing in a for theta > 0 and nonincreasing for theta < 0), evaluated exactly
//      at its breakpoints with outward rounding (concavity_side), and <= sum_h U'_h.
//  The screen value is the smaller of the two stages' values (both are upper bounds). A
//  candidate is dropped only if it is below thr_lo (common) or x_n (sum). n = 0 is compared
//  exactly (score 0). The CPU's own bound skipping (scan_cpu.cpp) relies on the same
//  per-stratum bounds; debug_verify checks every survivor's value against the CPU's.
//
// HISTOGRAM (HIST, R = 1): the signed common z (strata_score does not matter) in float:
// no informative stratum -> 0 exactly; one -> g2_hist exactly as the unstratified kernels
// (so one stratum reproduces their bins); more -> strat_hist_z, or strat_double where that
// declines. STRAT adds the site-side stratified histogram exactly as scan_kernel.
//
// CONTRAST (M9, top-K only, ss_score == 2): every StratumRange is a (group x stratum) cell and
// carries its group in `group`. A candidate with fewer than two groups that have an
// informative cell is untestable: it scores 0 exactly and is counted in counters[3], as on
// the CPU (ContrastSolver). Screen (M9c; see "certified screen of the group contrast" above):
//   stage 1 (every candidate; one pass over the cells, the tables are not kept):
//     min(sum_h cheap D(c_h; 0), sum_h cheap D(c_h; theta_a)) >= g2_sum or g2_het(all),
//     theta_a = the first informative cell's observed log contrast (host order: largest
//     cell first), each term g2_cheap's construction with the target theta;
//   stage 2 (stage-1 survivors, and every candidate in mode All so that the host can rescore
//     in bound order): contrast_stage2, refined primal bounds at the weighted mean theta1
//     minus the groups' dual lower bounds (stratified contrasts).
// The screen value min(stage 1, stage 2) is compared with thr_lo and stored in surv_bound.
template <int K, int R, bool HIST, bool STRAT, bool CONTRAST = false>
__global__ void __launch_bounds__(256) strata_kernel(const Params p) {
  static_assert(!STRAT || HIST, "site-side stratified histogram needs HIST");
  static_assert(!CONTRAST || !HIST, "the contrast kernels are top-K only");
  static_assert(!HIST || R == 1, "histogram strata kernels keep one option's tables");
  constexpr int H = 1 << (K - 1);
  constexpr int NC = 1 << K;
  __shared__ unsigned int sh_hist[HIST ? kHistBins : 1];
  if (HIST) {
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh_hist[i] = 0;
    __syncthreads();
  }
  unsigned long long n_eval = 0, n_skip = 0;
  unsigned int n_unid = 0;
  const std::int64_t total_blocks = p.n_segs * p.n_items;
  const std::int64_t ncp = p.ncp;
  const int L = p.L;
  const int cc = p.c;
  // CONTRAST: bounds also in mode All, for the host's ordered rescoring (surv_bound).
  const bool need_bound = p.debug || p.mode == kModeThreshold || (CONTRAST && p.mode == kModeAll);
  int tabs[HIST ? kMaxHistStrata * NC : 1];
  (void)tabs;

  for (std::int64_t bi = blockIdx.x; bi < total_blocks; bi += gridDim.x) {
    const std::int64_t si = bi / p.n_items;
    const std::int64_t item = p.item0 + (bi - si * p.n_items);
    const Segment& seg = p.segs[si];
    const int t = threadIdx.x;
    if (t >= seg.n) continue;
    const std::int64_t gci = item / p.nqp;
    const std::int64_t qp = item - gci * p.nqp;
    const GroupChunk& gc = p.gcs[gci];
    const int aB = seg.aB0 + t;

    const unsigned int* pcol[K - 1];
    bool pvalid = true;
    int smaf = 255;
    {
      int qq = static_cast<int>(qp);
#pragma unroll
      for (int j = K - 2; j >= 0; --j) {
        const int ch = qq % cc;
        qq /= cc;
        const int locus = (j < p.ku) ? seg.outer[j] : aB + gc.pre_off[j - p.ku];
        const std::int64_t dc = static_cast<std::int64_t>(ch) * L + locus;
        pvalid = pvalid && (p.valid[dc] != 0);
        pcol[j] = p.words + dc;
        if constexpr (STRAT) smaf = min(smaf, static_cast<int>(p.strat_maf[dc]));
      }
    }
    const int nopt = gc.n_opt;
    const unsigned int* lcol[R];
    bool use[R];
    bool any = false;
    unsigned char lmaf[STRAT ? R : 1];
    (void)lmaf;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      use[r] = false;
      lcol[r] = p.words + p.zero_col;
      if (r < nopt) {
        const int locus = aB + gc.last_off[r];
        if (locus < L) {
          const std::int64_t dc = static_cast<std::int64_t>(gc.last_ch[r]) * L + locus;
          if (pvalid && p.valid[dc]) {
            use[r] = true;
            lcol[r] = p.words + dc;
            ++n_eval;
            any = true;
            if constexpr (STRAT) lmaf[r] = static_cast<unsigned char>(min(smaf, static_cast<int>(p.strat_maf[dc])));
          } else {
            ++n_skip;
          }
        }
      }
    }
    if (!any) continue;

    const std::uint64_t rank_base = static_cast<std::uint64_t>(seg.rank0) +
                                    static_cast<std::uint64_t>(t) * static_cast<std::uint64_t>(p.strideB) +
                                    static_cast<std::uint64_t>(qp) * static_cast<std::uint64_t>(cc);

    float usum[R], upos[R], uneg[R];
    int ninf[R];
    int gfirst[CONTRAST ? R : 1];
    bool gmulti[CONTRAST ? R : 1];
    // CONTRAST (M9c): upos = primal bound at the anchor theta tha (the first informative cell's
    // observed log contrast; the host puts the largest cell first), uneg = sum of the cells'
    // inverse-variance weights 1 / S_h, wf = sum of weight x observed log contrast.
    float tha[CONTRAST ? R : 1], wf[CONTRAST ? R : 1];
    (void)gfirst;
    (void)gmulti;
    (void)tha;
    (void)wf;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      usum[r] = upos[r] = uneg[r] = 0.0f;
      ninf[r] = 0;
      if constexpr (CONTRAST) {
        gfirst[r] = -1;
        gmulti[r] = false;
        tha[r] = __int_as_float(0x7fffffff);
        wf[r] = 0.0f;
      }
    }
    for (int h = 0; h < p.ss_n; ++h) {
      const StratumRange sr = p.ss[h];
      unsigned int accp[H];
      unsigned int acc[R][H];
#pragma unroll
      for (int T = 0; T < H; ++T) {
        accp[T] = 0;
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r][T] = 0;
      }
      const int w1 = sr.w0 + sr.nw;
#pragma unroll 2
      for (int w = sr.w0; w < w1; ++w) {
        const std::int64_t off = static_cast<std::int64_t>(w) * ncp;
        unsigned int pm[H];
        pm[0] = 0xffffffffu;
#pragma unroll
        for (int j = 0; j < K - 1; ++j) {
          const unsigned int v = __ldg(pcol[j] + off);
#pragma unroll
          for (int T = 0; T < (1 << j); ++T) pm[T | (1 << j)] = pm[T] & v;
        }
#pragma unroll
        for (int T = 1; T < H; ++T) accp[T] += __popc(pm[T]);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          if (r < nopt) {
            const unsigned int v = __ldg(lcol[r] + off);
#pragma unroll
            for (int T = 0; T < H; ++T) acc[r][T] += __popc(pm[T] & v);
          }
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (!use[r]) continue;
        int n[NC];
        n[0] = sr.size;
#pragma unroll
        for (int T = 1; T < H; ++T) n[T] = static_cast<int>(accp[T]);
#pragma unroll
        for (int T = 0; T < H; ++T) n[H | T] = static_cast<int>(acc[r][T]);
#pragma unroll
        for (int j = 0; j < K; ++j)
#pragma unroll
          for (int T = 0; T < NC; ++T)
            if (!(T & (1 << j))) n[T] -= n[T | (1 << j)];
        if (unidentifiable<K>(n)) continue;
        if constexpr (CONTRAST) {
          if (gfirst[r] < 0) gfirst[r] = sr.group;
          else if (sr.group != gfirst[r]) gmulti[r] = true;
        }
        if constexpr (HIST) {
#pragma unroll
          for (int x = 0; x < NC; ++x) tabs[ninf[r] * NC + x] = n[x];
        }
        ++ninf[r];
        if constexpr (CONTRAST) {
          if (need_bound) {
            float f0, S, Lm;
            cheap_pass1<K>(n, f0, S, Lm);
            usum[r] += cheap_theta<K>(n, f0, S, Lm, 0.0f, p.eps_abs);
            if (!(tha[r] == tha[r])) tha[r] = f0;
            upos[r] += cheap_theta<K>(n, f0, S, Lm, tha[r], p.eps_abs);
            const float w = 1.0f / S;
            uneg[r] += w;
            wf[r] += w * f0;
          }
        } else if (need_bound) {
          int sg;
          const float U = strat_cheap<K>(n, p.eps_abs, &sg);
          usum[r] += U;
          if (sg >= 0) upos[r] += U;
          if (sg <= 0) uneg[r] += U;
        }
      }
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
      if (!use[r]) continue;
      const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(gc.local[r]);
      bool unid = ninf[r] == 0;
      if constexpr (CONTRAST) unid = !gmulti[r];
      const float vsum = usum[r] * (1.0f + 2e-4f);
      const float vcom = fmaxf(upos[r], uneg[r]) * (1.0f + 2e-4f);
      // Screen value: stage 1 (cheap bounds), then stage 2 (refined bounds and, for the
      // common score, the concavity bound) for the stage-1 survivors (all with debug).
      // CONTRAST: the sum bound against thr_lo (p.ss_score == 2, so stage 2 is sum_h U'_h).
      float vs = (!CONTRAST && p.ss_score == 0) ? vcom : vsum;
      float vc = vsum;  // CONTRAST: the stage-1 primal bound (debug value v2)
      if constexpr (CONTRAST) {
        vc = upos[r] * (1.0f + 2e-4f);
        vs = fminf(vsum, vc);
      }
      const float cut = (CONTRAST || p.ss_score == 0)
                            ? p.thr_lo
                            : (p.mode == kModeThreshold ? p.ss_sum_thr[ninf[r]] : 0.0f);
      bool pass;
      if (unid) {
        pass = exact_pass(p, 0.0);
        ++n_unid;
      } else {
        if (p.debug || (p.mode == kModeThreshold && !(vs < cut)) || (CONTRAST && p.mode == kModeAll)) {
          float v2;
          if constexpr (CONTRAST) {
            const unsigned int* lc = lcol[0];
#pragma unroll
            for (int q = 1; q < R; ++q)
              if (q == r) lc = lcol[q];
            PrefixCols<K> pc;
#pragma unroll
            for (int j = 0; j < K - 1; ++j) pc.c[j] = pcol[j];
            float th1 = uneg[r] > 0.0f ? wf[r] / uneg[r] : 0.0f;
            if (!(th1 == th1) || fabsf(th1) > 1e30f) th1 = 0.0f;
            v2 = contrast_stage2<K>(p.ss, p.ss_n, ncp, p.eps_abs, th1, pc, lc);
          } else if constexpr (HIST) {
            v2 = stage2_tables<K>(tabs, ninf[r], p.eps_abs, p.ss_score);
          } else {
            const unsigned int* lc = lcol[0];
#pragma unroll
            for (int q = 1; q < R; ++q)
              if (q == r) lc = lcol[q];
            PrefixCols<K> pc;
#pragma unroll
            for (int j = 0; j < K - 1; ++j) pc.c[j] = pcol[j];
            v2 = stage2_recount<K>(p.ss, p.ss_n, ncp, p.eps_abs, p.ss_score, pc, lc);
          }
          vs = fminf(vs, v2);
        }
        pass = p.mode == kModeThreshold ? !(vs < cut) : p.mode == kModeAll;
      }
      float z = 0.0f;
      int hb = 0;
      if constexpr (HIST) {
        if (!unid) {
          if (ninf[r] == 1) {
            float delta, G;
            g2_hist<K>(tabs, p.eps_abs, false, &delta, &G);
            z = delta != 0.0f ? copysignf(sqrtf(fmaxf(G, 0.0f)), delta) : 0.0f;
          } else {
            z = strat_hist_z<K>(tabs, ninf[r]);
            if (z != z) z = static_cast<float>(strat_double<K>(tabs, ninf[r]));
          }
        }
        hb = hist_bin_d(static_cast<double>(z));
        atomicAdd(&sh_hist[hb], 1u);
      }
      if constexpr (STRAT) {
        const int locus0 = p.ku > 0 ? seg.outer[0] : aB;
        const std::int64_t region = locus0 / p.strat_region_size - p.strat_region0;
        const int sb = span_bin(p, aB + gc.last_off[r] - locus0);
        const std::int64_t stratum = (region * p.strat_n_maf + lmaf[r]) * p.strat_n_span + sb;
        atomicAdd(p.strat_hist + stratum * kHistBins + hb, 1ULL);
        if (unid) atomicAdd(p.strat_unid + stratum, 1ULL);
      }
      if constexpr (CONTRAST) {
        if (pass) append_bound(p, rank, unid ? 0.0f : vs, vsum, vc, static_cast<double>(ninf[r]));
      } else {
        if (pass) append(p, rank, nullptr, 0, vs, vsum, z, static_cast<double>(ninf[r]));
      }
    }
  }

#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    n_eval += __shfl_down_sync(0xffffffffu, n_eval, o);
    n_skip += __shfl_down_sync(0xffffffffu, n_skip, o);
    n_unid += __shfl_down_sync(0xffffffffu, n_unid, o);
  }
  if ((threadIdx.x & 31) == 0) {
    if (n_eval) atomicAdd(p.counters + 1, n_eval);
    if (n_skip) atomicAdd(p.counters + 2, n_skip);
    if (n_unid) atomicAdd(p.counters + 3, static_cast<unsigned long long>(n_unid));
  }
  if (HIST) {
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x)
      if (sh_hist[i]) atomicAdd(p.hist + i, static_cast<unsigned long long>(sh_hist[i]));
  }
}

// R of the strata kernels: without a histogram the default R of the unstratified g2 kernels
// (prefix reuse over R last-site options; kernels.cu r_for: 8 for k = 2, else 4); with one,
// R = 1 (each thread keeps one option's informative tables for the common-effect solve).
__host__ __device__ constexpr int r_strata(int K, bool hist) { return hist ? 1 : (K == 2 ? 8 : 4); }

template <int K>
cudaError_t dispatch_strata(const Params& p, int block, std::int64_t grid, cudaStream_t s) {
  const unsigned int g = static_cast<unsigned int>(grid);
  if (p.strat_hist) strata_kernel<K, 1, true, true><<<g, block, 0, s>>>(p);
  else if (p.histogram) strata_kernel<K, 1, true, false><<<g, block, 0, s>>>(p);
  else if (p.ss_score == 2) strata_kernel<K, r_strata(K, false), false, false, true><<<g, block, 0, s>>>(p);
  else strata_kernel<K, r_strata(K, false), false, false><<<g, block, 0, s>>>(p);
  return cudaGetLastError();
}

}  // namespace

int kernel_R_strata(int k, bool histogram) { return r_strata(k, histogram); }

int launch_strata(const Params& p, int block_threads, std::int64_t grid_blocks, void* stream) {
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  cudaError_t e;
  switch (p.k) {
    case 2: e = dispatch_strata<2>(p, block_threads, grid_blocks, s); break;
    case 3: e = dispatch_strata<3>(p, block_threads, grid_blocks, s); break;
    case 4: e = dispatch_strata<4>(p, block_threads, grid_blocks, s); break;
    case 5: e = dispatch_strata<5>(p, block_threads, grid_blocks, s); break;
    case 6: e = dispatch_strata<6>(p, block_threads, grid_blocks, s); break;
    default: e = cudaErrorInvalidValue;
  }
  return static_cast<int>(e);
}

}  // namespace cudak
}  // namespace hgsse
