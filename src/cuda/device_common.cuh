// Device helpers shared by the CUDA scan kernels (kernels.cu) and the sample-strata kernels
// (kernels_strata.cu): sign classes, the certified g2 bounds, the histogram solve g2_hist,
// coinfo, the histogram bin, survivor append. Moved here verbatim from kernels.cu (M6b) so
// that both translation units compile the same code; kernels.cu's header comment documents
// them (screen conservativeness, histogram accuracy). Internal linkage: each .cu gets its own
// copy.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "cuda/kernels.hpp"

namespace hgsse {
namespace cudak {
namespace {

constexpr float kU = 5.9604644775390625e-8f;  // unit roundoff of float, 2^-24

__host__ __device__ constexpr int popc_c(int x) {
  int n = 0;
  while (x) {
    n += x & 1;
    x >>= 1;
  }
  return n;
}
// g2 sign class s_x = (-1)^(k - popcount x): all-ones cell is +1.
template <int K>
__host__ __device__ constexpr bool spos(int x) {
  return ((K - popc_c(x)) & 1) == 0;
}

// phi(y) = e^y - 1 - y >= 0, accurate to a few ulp relative everywhere.
__device__ __forceinline__ float phi(float y) {
  if (fabsf(y) < 0.25f) {
    float p = 1.0f / 40320.0f;
    p = fmaf(p, y, 1.0f / 5040.0f);
    p = fmaf(p, y, 1.0f / 720.0f);
    p = fmaf(p, y, 1.0f / 120.0f);
    p = fmaf(p, y, 1.0f / 24.0f);
    p = fmaf(p, y, 1.0f / 6.0f);
    p = fmaf(p, y, 0.5f);
    return p * y * y;
  }
  return (expf(y) - 1.0f) - y;
}

// Certified float upper bound on G2 for the tilt of base table b (see header comment).
// lb[x] = computed ln b_x, lc[x] = computed ln c_x (unused where c_x == 0).
template <int K>
__device__ __forceinline__ float tilt_bound(const int* c, const float* b, const float* lb,
                                            const float* lc, float Lm, float eps_abs,
                                            float* D_out) {
  constexpr int N = 1 << K;
  float lam = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) lam += spos<K>(x) ? lb[x] : -lb[x];
  lam *= 1.0f / static_cast<float>(N);
  const float dlam = static_cast<float>(N + 8) * kU * Lm;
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
      const float cf = static_cast<float>(c[x]);
      const float t = (lc[x] - lb[x]) + (spos<K>(x) ? lam : -lam);
      D += cf * phi(-t);
      E += fabsf(cf - q) * dt + cf * dt * dt;
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  *D_out = D;
  const float U = 2.0f * (D + 2.0f * E) * (1.0f + 1e-6f) + eps_abs;
  return (U == U && U < 3.0e38f) ? U : __int_as_float(0x7f800000);
}

template <int K>
__device__ __forceinline__ bool unidentifiable(const int* c) {
  constexpr int N = 1 << K;
  int mp = c[N - 1], mm = c[N - 2];  // N-1 is +, N-2 (one bit off) is -
#pragma unroll
  for (int x = 0; x < N; ++x) {
    if (spos<K>(x)) mp = min(mp, c[x]);
    else mm = min(mm, c[x]);
  }
  return mp == 0 && mm == 0;
}

// Cheap bound: tilt of the one-Newton-step table. With c'_x = c_x (or 1/2 where c_x = 0),
// r_x ~ 1/c'_x (any float values: they only define the base table) and
// d = f0 / sum r, f0 = sum_x s_x ln c'_x, take ln b_x = ln c'_x - u_x with u_x = d s_x r_x.
// Then lambda = mean(s ln b) = (f0 - d sum r) / N (~ 0) and t_x = ln(c_x/q_x) = u_x + lambda s_x,
// so no logs of b are needed: N __logf + N rcp + polynomials. q is a first-order
// approximation of the MLE, hence the bound is tight to second order (unlike the tilt of c
// itself, whose ratio to G2 is about mean(c) mean(1/c) for unbalanced tables).
// Error: lambda' carries the log / summation errors of f0 ((N+6) u Lm) and of d sum r
// ((2N+2) u |f0| / N <= (2N+2) u Lm): dlam = (3N + 16) u Lm; dt = dlam + u |t|.
template <int K>
__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// Two passes over the cells and no per-cell arrays (register pressure): pass 1 forms f0, S
// and Lm; pass 2 recomputes r_x (rcp.approx is deterministic, so both passes see the same
// r_x, i.e. the same base table) and accumulates D and its error bound.
template <int K>
__device__ float g2_cheap(const int* c, float eps_abs) {
  constexpr int N = 1 << K;
  float f0 = 0.0f, S = 0.0f, Lm = 1.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float cp = c[x] > 0 ? static_cast<float>(c[x]) : 0.5f;
    const float l = __logf(cp);
    f0 += spos<K>(x) ? l : -l;
    S += rcp_approx<K>(cp);
    Lm = fmaxf(Lm, fabsf(l));
  }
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
      E += cp * (fabsf(ph - t) * dt + dt * dt);  // |c - q| = c |e^-t - 1| = c |phi(-t) - t|
    }
  }
  E += static_cast<float>(N + 128) * kU * D;
  const float U = 2.0f * (D + 2.0f * E) * (1.0f + 1e-6f) + eps_abs;
  return (U == U && U < 3.0e38f) ? U : __int_as_float(0x7f800000);
}

// Refined bound: bracketed float Newton for delta (as the CPU solver, fewer iterations),
// then the tilt of b = c - delta s. Requires an identifiable table. Returns U', sets delta
// and D' (2 D' ~ G2, used for the histogram).
template <int K>
__device__ float g2_refined(const int* c, float eps_abs, float* delta_out, float* D_out) {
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
  *delta_out = d;
  float b[N], lb[N], lc[N];
  float Lm = 1.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    b[x] = spos<K>(x) ? cf[x] - d : cf[x] + d;
    if (!(b[x] > 0.0f)) {
      *D_out = 0.0f;
      return __int_as_float(0x7f800000);  // no valid base table: keep the candidate
    }
    lb[x] = logf(b[x]);
    lc[x] = c[x] > 0 ? logf(cf[x]) : 0.0f;
    Lm = fmaxf(Lm, fmaxf(fabsf(lb[x]), fabsf(lc[x])));
  }
  return tilt_bound<K>(c, b, lb, lc, Lm, eps_abs, D_out);
}

// hgsse::g2 (core/stats.cpp) replicated in double on the device: the same bracketed Newton
// with bisection fallback, start, tolerance (1e-12 x interval width) and G2 form; CUDA's log
// instead of fdlibm's (both < 1 ulp), so the result agrees with the CPU's to rounding.
// Used by g2_hist only where the CPU's own solver is the limiting accuracy (see there).
template <int K>
__device__ __noinline__ void g2_double(const int* c, double* delta_out, double* G_out) {
  constexpr int N = 1 << K;
  double lo_min = 1e300, hi_min = 1e300;
  for (int x = 0; x < N; ++x) {
    const double cx = static_cast<double>(c[x]);
    if (spos<K>(x)) hi_min = fmin(hi_min, cx);
    else lo_min = fmin(lo_min, cx);
  }
  const double lo = -lo_min, hi = hi_min;
  const double width = hi - lo;
  const double tol = 1e-12 * width;
  double a = lo, b = hi;
  double d = (lo < 0.0 && 0.0 < hi) ? 0.0 : 0.5 * (lo + hi);
  double result = d;
  bool done = false;
  for (int it = 0; it < 200; ++it) {
    double f = 0.0, fp = 0.0;
    for (int x = 0; x < N; ++x) {
      const double m = spos<K>(x) ? static_cast<double>(c[x]) - d : static_cast<double>(c[x]) + d;
      const double lm = log(m);
      f += spos<K>(x) ? lm : -lm;
      fp -= 1.0 / m;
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
    if (fabs(step) <= tol || (b - a) <= tol) {
      result = d_new;
      done = true;
      break;
    }
    d = d_new;
  }
  if (!done) result = d;
  d = result;
  double sum = 0.0;
  for (int x = 0; x < N; ++x) {
    const double cx = static_cast<double>(c[x]);
    const double m = spos<K>(x) ? cx - d : cx + d;
    if (c[x] > 0) sum += cx * log(cx / m) - cx + m;
    else sum += m;
  }
  *delta_out = d;
  *G_out = fmax(0.0, 2.0 * sum);
}

// Histogram solve (histogram kernels only; see the header comment). Identifiable tables.
// Let the "near" sign class be the one whose minimum cell cn bounds delta on the side of the
// root (decided by the sign of f at the midpoint of the feasible interval). With e > 0 the
// distance of delta from that end, every fitted cell is m_x = A_x + e (near class,
// A_x = c_x - cn >= 0) or A_x - e (far class, A_x = c_x + cn), and F(e) = sum_far ln m -
// sum_near ln m is decreasing with a single root. Phase 1: Newton (bracketed, bisection
// fallback) in u = ln e from delta = 0, where the near cells with A_x = 0 contribute exactly
// -u: F is nearly linear in u when the root is close to the end (any distance, even below the
// float range), and smooth elsewhere; it uses intrinsic logs (hist_F_fast) and stops at a
// relative step of 1e-3. Phase 2: two Newton steps in e itself with the accurate F, which
// recover full float precision of e (quadratic convergence). The accurate F is summed over
// the pairs (x, x ^ 1), which are of opposite classes, as ln(m_far / m_near) =
// log1p((m_far - m_near) / m_near) with m_far - m_near = (A_far - A_near) - 2 e (log of the
// ratio itself when it is far from 1): the terms are small near the null, so F is accurate to
// a few ulps of its terms rather than of ln M. Returns the certified bound U' of the tilt of
// b = m (as g2_refined; +inf if some m is not a positive float; 0 when !bound, i.e. the caller
// does not need it), delta' and G' = 2 sum [c phi(-t) (c > 0), m (c = 0)],
// t = ln(c / m) = log1p((c - m) / m), the deviance at delta'. (G' is first order in the
// delta error, hence the care with F.) Accuracy against the CPU's z on adversarial tables
// (tests/test_measurement.py): |dz| - 1e-6 |z| <= 3e-6 for M <= 5000, <= 3e-5 at M = 1e6.
// ln(num / den) for positive num, den given diff = num - den: log1p(diff / den) when the ratio
// is near 1 (no cancellation), else log(num / den) (log1p of an argument near -1 would lose
// the relative precision of num / den).
__device__ __forceinline__ float log_ratio(float num, float den, float diff) {
  const float x = diff / den;
  return fabsf(x) < 0.5f ? log1pf(x) : logf(num / den);
}

template <int K>
__device__ __forceinline__ float hist_F(const int* c, bool near_pos, int cn, float e, float u,
                                        float* S_out, int* n0_out) {
  constexpr int N = 1 << K;
  float F = 0.0f, S = 0.0f;
  int n0 = 0;
#pragma unroll
  for (int x = 0; x < N; x += 2) {
    const bool x_near = spos<K>(x) == near_pos;
    const int An = x_near ? c[x] - cn : c[x + 1] - cn;
    const int Af = x_near ? c[x + 1] + cn : c[x] + cn;
    const float mf = static_cast<float>(Af) - e;
    float term;
    if (An == 0) {
      ++n0;
      term = e > 1e-20f ? log_ratio(mf, e, static_cast<float>(Af) - 2.0f * e) : logf(mf) - u;
    } else {
      const float mn = static_cast<float>(An) + e;
      const float rn = 1.0f / mn;
      const float xr = (static_cast<float>(Af - An) - 2.0f * e) * rn;  // m_far / m_near - 1
      term = fabsf(xr) < 0.5f ? log1pf(xr) : logf(mf * rn);
      S += e * rn;
    }
    S += e / mf;
    F += term;
  }
  *S_out = S;
  *n0_out = n0;
  return F;
}

// F, S and n0 as hist_F with intrinsic log and reciprocal: the cheap first phase of g2_hist
// (absolute error of F ~1e-6, removed by the accurate final Newton steps).
template <int K>
__device__ __forceinline__ float hist_F_fast(const int* c, bool near_pos, int cn, float e, float u,
                                             float* S_out, int* n0_out) {
  constexpr int N = 1 << K;
  float F = 0.0f, S = 0.0f;
  int n0 = 0;
#pragma unroll
  for (int x = 0; x < N; x += 2) {
    const bool x_near = spos<K>(x) == near_pos;
    const int An = x_near ? c[x] - cn : c[x + 1] - cn;
    const int Af = x_near ? c[x + 1] + cn : c[x] + cn;
    const float mf = static_cast<float>(Af) - e;
    if (An == 0) {
      ++n0;
      F += __logf(mf) - u;
    } else {
      const float rn = __frcp_rn(static_cast<float>(An) + e);
      F += __logf(mf * rn);
      S += e * rn;
    }
    S += e * __frcp_rn(mf);
  }
  *S_out = S;
  *n0_out = n0;
  return F;
}

template <int K>
__device__ float g2_hist(const int* c, float eps_abs, bool bound, float* delta_out, float* G_out) {
  constexpr int N = 1 << K;
  int mn = 0x7fffffff, mp = 0x7fffffff;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    if (spos<K>(x)) mp = min(mp, c[x]);
    else mn = min(mn, c[x]);
  }
  const float half = 0.5f * static_cast<float>(mp + mn);  // half the interval width
  float fmid = 0.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const float l = logf(static_cast<float>(c[x] - (spos<K>(x) ? mp : mn)) + half);
    fmid += spos<K>(x) ? l : -l;
  }
  // f(mid) > 0: the root is above the midpoint (near class +, end hi = mp); else near class -
  // (end lo = -mn).
  const bool near_pos = fmid > 0.0f;
  const int cn = near_pos ? mp : mn;
  float ua = -2000.0f, ub = logf(half);
  // Start at delta = 0 (e = cn) when it lies in the bracket, else at the midpoint.
  float e = (cn > 0 && static_cast<float>(cn) < half) ? static_cast<float>(cn) : half;
  float u = logf(e);
  // Phase 1: bracketed Newton in u = ln e with the cheap F; a small step is taken as a Newton
  // step in e itself (e += e F / F'), equal to first order and exact in e.
  for (int it = 0; it < 64; ++it) {
    float S;
    int n0;
    const float F = hist_F_fast<K>(c, near_pos, cn, e, u, &S, &n0);
    if (F == 0.0f) break;
    if (F > 0.0f) ua = u;
    else ub = u;
    const float st = F / (S + static_cast<float>(n0));
    if (fabsf(st) <= 0.25f) {
      e += e * st;
      u += st;
      if (fabsf(st) <= 1e-3f) break;
      continue;
    }
    // (Converged test before the bracket test: u + st may round onto the end just set.)
    float un = u + st;
    if (!(ua < un && un < ub)) un = 0.5f * (ua + ub);
    if (fabsf(un - u) <= 1e-3f * fmaxf(1.0f, fabsf(u))) {
      u = un;
      e = expf(u);
      break;
    }
    u = un;
    e = expf(u);
  }
  // Phase 2: two Newton steps in e with the accurate F (quadratic convergence from phase 1;
  // full float precision of e).
#pragma unroll 1
  for (int it = 0; it < 2; ++it) {
    if (!(e > 1e-20f)) break;
    float S;
    int n0;
    const float F = hist_F<K>(c, near_pos, cn, e, u, &S, &n0);
    const float st = F / (S + static_cast<float>(n0));
    if (!(fabsf(st) <= 0.25f)) break;
    e += e * st;
    u += st;
  }
  const float dn = static_cast<float>(cn) - e;  // c - m on near cells (-dn on far cells)
  *delta_out = near_pos ? dn : -dn;             // delta' = mp - e (near +) or e - mn (near -)
  float G = 0.0f;
  float b[N];
  bool bok = true;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    const bool near = spos<K>(x) == near_pos;
    const int A = near ? c[x] - cn : c[x] + cn;
    const float m = near ? static_cast<float>(A) + e : static_cast<float>(A) - e;
    b[x] = m;
    bok = bok && m > 0.0f;
    if (c[x] == 0) {
      G += m;
    } else {
      float t;
      if (near && A == 0 && !(e > 1e-20f)) t = logf(static_cast<float>(c[x])) - u;  // m ~ 0
      else t = log_ratio(static_cast<float>(c[x]), m, near ? dn : -dn);
      G += static_cast<float>(c[x]) * phi(-t);
    }
  }
  *G_out = 2.0f * G;
  // A non-empty cell whose fitted value e is tiny: G2 grows like 2 cn ln(cn / e), and the
  // CPU resolves delta only to 1e-12 x the interval width (absolute), so its G2 (the reported
  // score, which the histogram must match) is then set by that tolerance rather than by the
  // true root. Replicate the CPU solve in double for these (rare) tables. The CPU's G2 there
  // may also exceed the minimum deviance that the tilt bound certifies (the deviance along
  // c - delta s is first order in the CPU's delta error), so no bound is given: U' = +inf
  // keeps the candidate for the exact host rescoring.
  const bool cpu_limited = cn > 0 && e < 1e-6f * static_cast<float>(cn) * static_cast<float>(mp + mn);
  if (cpu_limited) {
    double dd, GG;
    int cc[N];  // private copy: passing c itself to the noinline call would pin the
#pragma unroll  // caller's cell array to local memory on every path
    for (int x = 0; x < N; ++x) cc[x] = c[x];
    g2_double<K>(cc, &dd, &GG);
    *delta_out = static_cast<float>(dd);
    *G_out = static_cast<float>(GG);
    return bound ? __int_as_float(0x7f800000) : 0.0f;  // (nothing else live across the call)
  }
  if (!bound) return 0.0f;
  if (!bok) return __int_as_float(0x7f800000);  // no valid base table: keep the candidate
  float lb[N], lc[N];
  float Lm = 1.0f;
#pragma unroll
  for (int x = 0; x < N; ++x) {
    lb[x] = logf(b[x]);
    lc[x] = c[x] > 0 ? logf(static_cast<float>(c[x])) : 0.0f;
    Lm = fmaxf(Lm, fmaxf(fabsf(lb[x]), fabsf(lc[x])));
  }
  float D;
  return tilt_bound<K>(c, b, lb, lc, Lm, eps_abs, &D);
}

// Co-information |I| in bits, bit-identical to hgsse::coinfo (same operation order).
template <int K>
__device__ double coinfo_dev(const int* cells, const double* tab, double log2N, double Nd) {
  constexpr int full = (1 << K) - 1;
  double total = 0.0;
  for (int T = full; T >= 1; --T) {
    const int comp = full & ~T;
    double e = 0.0;
    int y = T;
    while (true) {
      int m = 0;
      int z = comp;
      while (true) {
        m += cells[y | z];
        if (z == 0) break;
        z = (z - 1) & comp;
      }
      e = __dadd_rn(e, tab[m]);
      if (y == 0) break;
      y = (y - 1) & T;
    }
    const double H = __dsub_rn(log2N, __ddiv_rn(e, Nd));
    total = (__popc(T) & 1) ? __dadd_rn(total, H) : __dadd_rn(total, -H);
  }
  return fabs(total);
}

// hgsse::hist_bin in double (no contraction: (v + 12) * 20 is add-then-multiply; the tail
// index comes from the IEEE bits of |v|, as on the CPU).
__device__ __forceinline__ int hist_bin_d(double v) {
  if (!(v == v)) return 0;
  const double t = floor(__dmul_rn(__dadd_rn(v, 12.0), 20.0));
  if (t >= 0.0 && t < static_cast<double>(kHistInner)) return static_cast<int>(t) + 1 + kHistTail;
  const unsigned long long u = static_cast<unsigned long long>(__double_as_longlong(fabs(v)));
  const int E = static_cast<int>((u >> 52) & 0x7ffULL) - 1023;
  const int top2 = static_cast<int>((u >> 50) & 3ULL);
  const int j = max(0, 4 * E + top2 - 14);
  if (v > 0.0) return j >= kHistTail ? kHistBins - 1 : kHistInner + kHistTail + 1 + j;
  return j >= kHistTail ? 0 : kHistTail - j;
}

__device__ __forceinline__ bool exact_pass(const Params& p, double s) {
  if (p.mode == kModeAll) return true;
  if (p.mode == kModeNone) return false;
  return p.strict ? (s > p.thr) : (s >= p.thr);
}

__device__ __forceinline__ void append(const Params& p, std::uint64_t rank, const int* cells,
                                       int ncells, double v0, double v1, double v2 = 0.0,
                                       double v3 = 0.0) {
  const unsigned long long idx = atomicAdd(p.counters, 1ULL);
  if (static_cast<std::int64_t>(idx) < p.capacity) {
    p.surv_rank[idx] = rank;
    if (p.debug) {
      for (int x = 0; x < 64; ++x) p.surv_cells[idx * 64 + x] = x < ncells ? cells[x] : -1;
      p.surv_value[idx * 4] = v0;
      p.surv_value[idx * 4 + 1] = v1;
      p.surv_value[idx * 4 + 2] = v2;
      p.surv_value[idx * 4 + 3] = v3;
    }
  }
}

// Span bin: number of span edges <= span (edges strictly ascending).
__device__ __forceinline__ int span_bin(const Params& p, int span) {
  int sb = 0;
  while (sb < p.strat_n_span - 1 && p.strat_span_edges[sb] <= span) ++sb;
  return sb;
}

}  // namespace
}  // namespace cudak
}  // namespace hgsse
