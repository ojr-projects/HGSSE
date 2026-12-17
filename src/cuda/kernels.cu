// CUDA scan kernels (spec §6, GPU bullet). See kernels.hpp for the work decomposition and
// scan_cuda.cpp for the host side (batching, thresholds, overflow, exact rescoring).
//
// Per thread and work item: k-1 prefix columns (shared by up to R last-site options) and R
// last columns. For every 32-bit word the 2^(k-1) prefix AND-monomials are built once in
// registers and each option adds popc(monomial & last) to its 2^(k-1) accumulators, so a
// candidate costs 2^(k-1) AND+POPC per word instead of 2^k - k - 1 (prefix reuse across the
// innermost loop). Counts are exact int32; the 2^k cell table follows by superset Möbius
// inversion. The score stage then decides whether the candidate is a *survivor*: survivors
// are recounted and rescored by the host in double with the CPU code, so nothing computed
// here ever reaches a reported score.
//
// SCREEN CONSERVATIVENESS (why no true top-K member can be lost)
// ----------------------------------------------------------------
// The host passes thr = the current K-th best exact (CPU double) score, which never exceeds
// the final K-th best, or min_score. A candidate must be appended whenever its CPU score
// could beat thr.
//
//  * parity: popcount(XOR) is an exact integer and score = |(M - 2x) / M| is evaluated with
//    the same IEEE double operations as the CPU (parity_from_xor), so it is bit-identical;
//    the comparison is exact (strict '>' when every hit already kept has a smaller rank than
//    every candidate of the launch, otherwise '>=').
//  * coinfo: evaluated in double in exactly the CPU's operation order (same nlog2n values,
//    copied from the host table; log2 M from the host; explicit _rn intrinsics so nothing is
//    contracted into FMAs), hence bit-identical; exact comparison as for parity.
//  * g2: the screen value is a certified float upper bound U' on G2:
//      G2 = 2 min_{q in E} D(c||q), E = positive tables without k-way interaction, so
//      2 D(c||q) >= G2 for every q in E (see stats.cpp). We take q = b exp(-lambda s) with
//      lambda = 2^-k sum_x s_x ln b_x for a positive base table b: q is in E exactly for the
//      exact lambda. Two choices of b:
//        cheap:   b = c' exp(-d s / c') (c' = c, or 1/2 for zero cells; d = one Newton step
//                 of the delta equation from 0): N __logf + N rcp, no solve (g2_cheap);
//        refined: b = c - delta s, delta from a bracketed float Newton solve (tight: U' - G2
//                 is second order in the delta error).
//      D = sum_{c>0} c phi(-t_x) + sum_{c=0} q_x with t_x = ln(c_x/b_x) + lambda s_x and
//      phi(y) = e^y - 1 - y >= 0 (all terms non-negative: no cancellation in the sum).
//      The float evaluation error is bounded per candidate from the documented accuracy of
//      the intrinsics (__logf: 2^-21.41 abs on [0.5,2], 3 ulp elsewhere; logf 1 ulp; __expf
//      2 + 1.16|x| ulp) and recursive-summation bounds (n-1)u sum|x_i| (u = 2^-24):
//        |lambda' - lambda| <= dlam  (refined: (N+8) u Lm; cheap: (3N+16) u Lm),
//                                     Lm = max(1, max_x |ln b_x|, |ln c_x|), N = 2^k
//        |t'_x - t_x|       <= dt    (refined: dlam + 16 u Lm; cheap: dlam + 2 u |t|)
//        |dD|  <= sum_{c>0} (|c - q| dt + c dt^2) + sum_{c=0} q (dt + (4 + 2|t|) u)
//                 + (N + 128) u D'
//      (d term / d t = c - q; per-term rounding of phi and the products <= 128 u term).
//      U' = 2 (D' + 2 |dD|) (1 + 1e-6) + eps_abs, where the factor 2 on |dD| is slack and
//      eps_abs = 1e-9 + 1e-11 M covers the CPU's own double rounding of G2 (the same
//      allowance the CPU bound-skip uses). Any non-finite intermediate gives U' = +inf.
//      A candidate is dropped only if U' < thr_lo = thr (1 - margin) rounded down to float,
//      i.e. only if its CPU score is provably below thr. Tables that are unidentifiable
//      (a zero cell of each sign) have G2 = 0 exactly and are compared exactly.
//    The cheap bound is computed for every candidate; only those that pass it pay for the
//    refined bound (a float Newton solve plus 2^k accurate logs).
//
// HISTOGRAM: parity and coinfo values are bit-identical to the CPU's, so their histograms
// are exact. For g2 the histogram value is z' = sign(delta') sqrt(2 D') from the float solve
// (|z' - z| is tiny but not zero), so the g2 histogram is approximate: a candidate whose z
// lies within ~1e-4 of a bin edge may land in the neighbouring bin. Every candidate is
// binned (no subsampling).
//
// UNIDENTIFIABLE TABLES (g2 histogram kernels only, as on the CPU): tables with a zero cell
// of each sign class are counted exactly (integer test on the exact table) in counters[3].
//
// STRATIFIED HISTOGRAM (g2 only, template parameter STRAT): each candidate's histogram bin
// is also counted in the histogram of its stratum (region of the first site's locus, MAF
// bin = minimum over its columns, span bin), with the same definition as the CPU engine.
// Stratum indices are exact; the bin is the same approximate float z as the global g2
// histogram. Global-memory atomics into a per-launch scratch array (see Params). The
// kernels with STRAT = false contain none of this code, so a scan without the stratified
// histogram runs exactly the kernels it ran before.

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

// hgsse::hist_bin in double (no contraction: (v + 12) * 20 is add-then-multiply).
__device__ __forceinline__ int hist_bin_d(double v) {
  if (!(v == v)) return 0;
  const double t = floor(__dmul_rn(__dadd_rn(v, 12.0), 20.0));
  if (t < 0.0) return 0;
  if (t >= 480.0) return kHistBins - 1;
  return static_cast<int>(t) + 1;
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

template <int K, int MET, bool HIST, int R, bool STRAT = false>
__global__ void __launch_bounds__(256) scan_kernel(const Params p) {
  static_assert(!STRAT || (HIST && MET == kMetricG2), "stratified histogram: g2 only");
  constexpr int H = 1 << (K - 1);
  constexpr int NC = 1 << K;
  __shared__ unsigned int sh_hist[HIST ? kHistBins : 1];
  if (HIST) {
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x) sh_hist[i] = 0;
    __syncthreads();
  }
  unsigned long long n_eval = 0, n_skip = 0, n_unid = 0;
  const std::int64_t total_blocks = p.n_segs * p.n_items;
  const std::int64_t ncp = p.ncp;
  const int nw = p.nw;
  const int L = p.L;
  const int cc = p.c;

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

    // Prefix columns (channel digits of qp, site 0 most significant).
    const unsigned int* pcol[K - 1];
    bool pvalid = true;
    int smaf = 255;  // STRAT: minimum MAF bin over the prefix columns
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
    unsigned char lmaf[STRAT ? R : 1];  // STRAT: candidate's MAF bin per option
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

    if constexpr (MET == kMetricParity) {
      unsigned int acc[R];
#pragma unroll
      for (int r = 0; r < R; ++r) acc[r] = 0;
      for (int w = 0; w < nw; ++w) {
        const std::int64_t off = static_cast<std::int64_t>(w) * ncp;
        unsigned int x = 0;
#pragma unroll
        for (int j = 0; j < K - 1; ++j) x ^= __ldg(pcol[j] + off);
#pragma unroll
        for (int r = 0; r < R; ++r)
          if (r < nopt) acc[r] += __popc(x ^ __ldg(lcol[r] + off));
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (!use[r]) continue;
        const int S = p.M - 2 * static_cast<int>(acc[r]);
        const double s = fabs(__ddiv_rn(static_cast<double>(S), static_cast<double>(p.M)));
        if (HIST) atomicAdd(&sh_hist[hist_bin_d(s)], 1u);
        if (exact_pass(p, s)) append(p, rank_base + static_cast<std::uint64_t>(gc.local[r]), nullptr, 0, s, s);
      }
    } else {
      // cnt[T] (T < H): prefix monomial counts; cnt[(r+1) H + T]: option r with the last site.
      int cnt[(R + 1) * H];
      {
        unsigned int accp[H];
        unsigned int acc[R][H];
#pragma unroll
        for (int T = 0; T < H; ++T) {
          accp[T] = 0;
#pragma unroll
          for (int r = 0; r < R; ++r) acc[r][T] = 0;
        }
#pragma unroll 2
        for (int w = 0; w < nw; ++w) {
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
        for (int T = 0; T < H; ++T) {
          cnt[T] = static_cast<int>(accp[T]);
#pragma unroll
          for (int r = 0; r < R; ++r) cnt[(r + 1) * H + T] = static_cast<int>(acc[r][T]);
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (!use[r]) continue;
        int n[NC];
        n[0] = p.M;
#pragma unroll
        for (int T = 1; T < H; ++T) n[T] = cnt[T];
#pragma unroll
        for (int T = 0; T < H; ++T) n[H | T] = cnt[(r + 1) * H + T];
        // superset Möbius inversion n_T -> c_x
#pragma unroll
        for (int j = 0; j < K; ++j)
#pragma unroll
          for (int T = 0; T < NC; ++T)
            if (!(T & (1 << j))) n[T] -= n[T | (1 << j)];
        const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(gc.local[r]);
        if constexpr (MET == kMetricG2) {
          bool pass;
          double v0 = 0.0, v1 = 0.0, v2 = 0.0, v3 = 0.0;
          int hb = 0;  // histogram bin (HIST)
          const bool unid = unidentifiable<K>(n);
          if (unid) {
            pass = exact_pass(p, 0.0);
            if (HIST) {
              hb = hist_bin_d(0.0);
              atomicAdd(&sh_hist[hb], 1u);
              ++n_unid;
            }
          } else if (HIST || p.debug) {
            float delta, D;
            const float U = g2_refined<K>(n, p.eps_abs, &delta, &D);
            if (HIST) {
              const float G = 2.0f * D;
              const float z = delta != 0.0f ? copysignf(sqrtf(fmaxf(G, 0.0f)), delta) : 0.0f;
              hb = hist_bin_d(static_cast<double>(z));
              atomicAdd(&sh_hist[hb], 1u);
            }
            v1 = U;
            if (p.debug) {
              v0 = g2_cheap<K>(n, p.eps_abs);
              v2 = 2.0 * static_cast<double>(D);
              v3 = delta;
            }
            pass = p.mode == kModeAll || (p.mode == kModeThreshold && !(U < p.thr_lo));
          } else if (p.mode == kModeThreshold) {
            const float U1 = g2_cheap<K>(n, p.eps_abs);
            pass = !(U1 < p.thr_lo);
            if (pass) {
              float delta, D;
              const float U2 = g2_refined<K>(n, p.eps_abs, &delta, &D);
              pass = !(U2 < p.thr_lo);
            }
          } else {
            pass = p.mode == kModeAll;
          }
          if constexpr (STRAT) {
            const int locus0 = p.ku > 0 ? seg.outer[0] : aB;
            const std::int64_t region = locus0 / p.strat_region_size - p.strat_region0;
            const int sb = span_bin(p, aB + gc.last_off[r] - locus0);
            const std::int64_t stratum =
                (region * p.strat_n_maf + lmaf[r]) * p.strat_n_span + sb;
            atomicAdd(p.strat_hist + stratum * kHistBins + hb, 1ULL);
            if (unid) atomicAdd(p.strat_unid + stratum, 1ULL);
          }
          if (pass) append(p, rank, n, NC, v0, v1, v2, v3);
        } else {  // coinfo
          double s = 0.0;
          if (HIST || p.mode == kModeThreshold || p.debug)
            s = coinfo_dev<K>(n, p.nlog2n, p.log2N, static_cast<double>(p.M));
          if (HIST) atomicAdd(&sh_hist[hist_bin_d(s)], 1u);
          if (exact_pass(p, s)) append(p, rank, n, NC, s, s);
        }
      }
    }
  }

  // Counters: warp reduction, then one atomic per warp.
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    n_eval += __shfl_down_sync(0xffffffffu, n_eval, o);
    n_skip += __shfl_down_sync(0xffffffffu, n_skip, o);
    if constexpr (HIST && MET == kMetricG2) n_unid += __shfl_down_sync(0xffffffffu, n_unid, o);
  }
  if ((threadIdx.x & 31) == 0) {
    if (n_eval) atomicAdd(p.counters + 1, n_eval);
    if (n_skip) atomicAdd(p.counters + 2, n_skip);
    if (n_unid) atomicAdd(p.counters + 3, n_unid);
  }
  if (HIST) {
    __syncthreads();
    for (int i = threadIdx.x; i < kHistBins; i += blockDim.x)
      if (sh_hist[i]) atomicAdd(p.hist + i, static_cast<unsigned long long>(sh_hist[i]));
  }
}

template <int K, int MET, bool HIST, int R, bool STRAT = false>
cudaError_t launch_t(const Params& p, int block, std::int64_t grid, cudaStream_t s) {
  scan_kernel<K, MET, HIST, R, STRAT><<<static_cast<unsigned int>(grid), block, 0, s>>>(p);
  return cudaGetLastError();
}

// R (last-site options per thread and work item) per (k, metric, variant). Variant 0 is the
// default chosen from measurements (bench/RESULTS.md); variants 1..5 force R = 1, 2, 4, 8,
// 16 (instantiated for g2 and parity only; R = 8 only for k <= 4 and R = 16 only for k <= 3
// unless parity; combinations that do not apply fall back to the default).
__host__ __device__ constexpr int r_for(int K, int MET, int variant) {
  const int def = MET == kMetricParity ? 8 : (K == 2 ? 8 : 4);  // measured: R = 4 for k = 3..6
  if (variant < 1 || variant > 5 || MET == kMetricCoinfo) return def;
  const int R = variant == 1 ? 1 : variant == 2 ? 2 : variant == 3 ? 4 : variant == 4 ? 8 : 16;
  if (MET != kMetricParity && ((R == 8 && K > 4) || (R == 16 && K > 3))) return def;
  return R;
}

template <int K, int MET, int V>
cudaError_t launch_v(const Params& p, int block, std::int64_t grid, cudaStream_t s) {
  return launch_t<K, MET, false, r_for(K, MET, V)>(p, block, grid, s);
}

template <int K, int MET>
cudaError_t dispatch_hist(const Params& p, int block, std::int64_t grid, int variant,
                          cudaStream_t s) {
  constexpr int R0 = r_for(K, MET, 0);
  if constexpr (MET == kMetricG2)
    if (p.strat_hist) return launch_t<K, MET, true, R0, true>(p, block, grid, s);
  if (p.histogram) return launch_t<K, MET, true, R0>(p, block, grid, s);
  if constexpr (MET != kMetricCoinfo) {
    switch (variant) {
      case 1: return launch_v<K, MET, 1>(p, block, grid, s);
      case 2: return launch_v<K, MET, 2>(p, block, grid, s);
      case 3: return launch_v<K, MET, 3>(p, block, grid, s);
      case 4: return launch_v<K, MET, 4>(p, block, grid, s);
      case 5: return launch_v<K, MET, 5>(p, block, grid, s);
      default: break;
    }
  }
  return launch_t<K, MET, false, R0>(p, block, grid, s);
}

template <int K>
cudaError_t dispatch_metric(const Params& p, int block, std::int64_t grid, int variant,
                            cudaStream_t s) {
  switch (p.metric) {
    case kMetricG2: return dispatch_hist<K, kMetricG2>(p, block, grid, variant, s);
    case kMetricCoinfo: return dispatch_hist<K, kMetricCoinfo>(p, block, grid, variant, s);
    default: return dispatch_hist<K, kMetricParity>(p, block, grid, variant, s);
  }
}

}  // namespace

int kernel_R(int k, int metric, int variant) { return r_for(k, metric, variant); }

int launch_scan(const Params& p, int block_threads, std::int64_t grid_blocks, int variant,
                void* stream) {
  // The histogram kernels always use the default R (variants are benchmarking knobs).
  Params q = p;
  cudaStream_t s = static_cast<cudaStream_t>(stream);
  cudaError_t e;
  switch (p.k) {
    case 2: e = dispatch_metric<2>(q, block_threads, grid_blocks, variant, s); break;
    case 3: e = dispatch_metric<3>(q, block_threads, grid_blocks, variant, s); break;
    case 4: e = dispatch_metric<4>(q, block_threads, grid_blocks, variant, s); break;
    case 5: e = dispatch_metric<5>(q, block_threads, grid_blocks, variant, s); break;
    case 6: e = dispatch_metric<6>(q, block_threads, grid_blocks, variant, s); break;
    default: e = cudaErrorInvalidValue;
  }
  return static_cast<int>(e);
}

}  // namespace cudak
}  // namespace hgsse
