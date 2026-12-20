// Standalone prototype (investigation only; not part of the engine): table-level counting
// for genotype data with c levels per site, k = 2..4, two sample groups (contrast) or one.
//
// Counting modes (all use the same AVX-512 AND+popcount reduction over a word-major buffer,
// the engine's PrefixKernel pattern, so differences are purely algorithmic):
//   engine : replicate HGSSE's one-hot channel scan: c channels per site (level 0 is its own
//            plane), every channel tuple (c^k per position tuple), 2^(k-1) reductions each
//            (the engine's H = 2^(K-1) AND monomials with the last column), Moebius to 2^k.
//   mono1  : one full c^k table per position tuple from "non-reference monomials"
//            N(S, levels) = #samples with site j at level v_j >= 1 for j in S; singles cached;
//            (c-1) * (c^(k-1) - 1) reductions per tuple; level-0 cells by subtraction.
//   mono2  : as mono1 plus a precomputed pair cache, so only monomials with >= 3 sites (and the
//            k = 2 pair itself) are counted: k=2: (c-1)^2, k=3: (c-1)^3, k=4: (c-1)(3(c-1)^2+(c-1)^3).
// Statistic modes (contrast data, G = 2):
//   none   : table only (checksum).
//   chan   : derive every one-hot channel table (c^k per tuple; for 'engine' they come
//            directly) and score it with the engine's own ContrastSolver::solve (no skipping).
//   chanb  : same with the engine's bound skipping at a fixed cut (g2 >= cut), as in
//            contrast_candidate.
//   omni   : omnibus (c-1)^k-df LR test of the (k+1)-way site x group term: IPF fit of the
//            model with every k-way margin of the c^k x 2 table, G2 vs saturated.
//   omnib  : omni with a closed-form screen: G2_omni <= min_j 2 N I(X_j ; Y | X_-j) (a
//            decomposable sub-model of the null); IPF only when the bound reaches cut.
//   mi     : 2 N MI(X ; Y) of the c^k x 2 table (association, what MPI3SNP/Fiuncho rank by).
//
// Input file: int32 M, L, c, G; uint8 group[M]; uint8 geno[L][M] (levels 0..c-1).
// Usage: table_kernel FILE k MODE STAT THREADS [CUT] [L_USE]
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/stats.hpp"
#include "core/strata.hpp"

using u64 = std::uint64_t;
using i64 = std::int64_t;

static int M, L, C, G;
static std::vector<int> gsize;
static std::vector<std::size_t> woff, nwg;
static std::size_t W;            // total words (groups concatenated, each padded)
static std::vector<u64> planes;  // [L][C][W] level planes (all levels, incl. 0)
static std::vector<std::uint16_t> single_cnt;  // [L][C][G]
static std::vector<std::uint16_t> pair_cnt;    // [L*L][(C-1)^2][G] (i<j used)
static int K;

static inline const u64* plane(int s, int v) { return &planes[((std::size_t)s * C + v) * W]; }

// acc[r] = sum_w popcount(buf[w*Rp + r] & v[w]) over w in [w0, w1), r < Rp.
// Rp is a power of two < 8, or a multiple of 8 (<= 32).
static inline void reduce(const u64* __restrict buf, int Rp, const u64* __restrict v,
                          std::size_t w0, std::size_t w1, u64* acc) {
  if (Rp >= 8) {
    const int R8 = Rp / 8;
    __m512i a[4] = {_mm512_setzero_si512(), _mm512_setzero_si512(), _mm512_setzero_si512(),
                    _mm512_setzero_si512()};
    for (std::size_t w = w0; w < w1; ++w) {
      const __m512i vw = _mm512_set1_epi64((long long)v[w]);
      const u64* row = buf + w * Rp;
      for (int r = 0; r < R8; ++r)
        a[r] = _mm512_add_epi64(a[r], _mm512_popcnt_epi64(_mm512_and_si512(
                                          _mm512_loadu_si512(row + 8 * r), vw)));
    }
    for (int r = 0; r < R8; ++r) _mm512_storeu_si512(acc + 8 * r, a[r]);
  } else {
    const int Gw = 8 / Rp;
    alignas(64) long long idx_arr[8];
    for (int l = 0; l < 8; ++l) idx_arr[l] = l / Rp;
    const __m512i idx = _mm512_load_si512(idx_arr);
    __m512i a = _mm512_setzero_si512();
    for (std::size_t w = w0; w < w1; w += Gw) {
      const std::size_t rem = w1 - w;
      const unsigned mk = rem >= (std::size_t)Gw ? (1u << Gw) - 1 : (1u << rem) - 1;
      const __m512i vv = _mm512_maskz_loadu_epi64((__mmask8)mk, v + w);
      const __m512i vw = _mm512_permutexvar_epi64(idx, vv);
      // buf has >= 8 words of slack; lanes past w1 meet zero v lanes and add nothing
      a = _mm512_add_epi64(a, _mm512_popcnt_epi64(_mm512_and_si512(
                                  _mm512_loadu_si512(buf + w * Rp), vw)));
    }
    alignas(64) u64 t[8];
    _mm512_store_si512(t, a);
    for (int r = 0; r < Rp; ++r) {
      u64 s = 0;
      for (int g = 0; g < Gw; ++g) s += t[g * Rp + r];
      acc[r] = s;
    }
  }
}

static int pad_R(int R) {
  if (R >= 8) return (R + 7) / 8 * 8;
  int p = 1;
  while (p < R) p <<= 1;
  return p;
}

static int ipow(int b, int e) {
  int r = 1;
  while (e-- > 0) r *= b;
  return r;
}

// ---------------------------------------------------------------- statistics
static double G2CUT = 50.0;

struct Stat {
  double best = 0.0;
  u64 n_scored = 0, n_ipf = 0, ipf_iters = 0, checksum = 0;
};

// Omnibus contrast: table n[x*2 + y], x in [0, C^K) (site 0 most significant digit... any
// fixed order), y in {0,1}. Margins: [X] and [X_-j, Y] for each j.
struct Omni {
  int D = 0, NX = 0;
  std::vector<int> mj[4];  // cell -> margin index of [X_-j, Y]
  int nm = 0;              // margin size of [X_-j, Y] = C^(K-1)*2
  std::vector<double> m, sm, tm;
  std::vector<double> nmarg[4];
  void init() {
    NX = ipow(C, K);
    D = NX * 2;
    nm = ipow(C, K - 1) * 2;
    for (int j = 0; j < K; ++j) {
      mj[j].resize(D);
      for (int x = 0; x < NX; ++x) {
        // digits of x: digit j = (x / C^j) % C
        int pj = ipow(C, j);
        int lo = x % pj, hi = x / (pj * C);
        int xm = hi * pj + lo;  // x without digit j
        for (int y = 0; y < 2; ++y) mj[j][x * 2 + y] = xm * 2 + y;
      }
      nmarg[j].resize(nm);
    }
    m.resize(D);
    sm.resize(nm);
  }
  // returns G2; iters out
  double fit(const i64* n, int& iters) {
    for (int j = 0; j < K; ++j) {
      std::fill(nmarg[j].begin(), nmarg[j].end(), 0.0);
      for (int d = 0; d < D; ++d) nmarg[j][mj[j][d]] += (double)n[d];
    }
    std::fill(m.begin(), m.end(), 1.0);
    const double tol = 1e-4;
    iters = 0;
    for (int it = 0; it < 500; ++it) {
      ++iters;
      double dev = 0.0;
      // [X]
      for (int x = 0; x < NX; ++x) {
        const double s = m[2 * x] + m[2 * x + 1];
        const double t = (double)(n[2 * x] + n[2 * x + 1]);
        dev = std::max(dev, std::fabs(s - t));
        const double f = s > 0 ? t / s : 0.0;
        m[2 * x] *= f;
        m[2 * x + 1] *= f;
      }
      for (int j = 0; j < K; ++j) {
        std::fill(sm.begin(), sm.end(), 0.0);
        const int* mp = mj[j].data();
        for (int d = 0; d < D; ++d) sm[mp[d]] += m[d];
        for (int q = 0; q < nm; ++q) {
          dev = std::max(dev, std::fabs(sm[q] - nmarg[j][q]));
          sm[q] = sm[q] > 0 ? nmarg[j][q] / sm[q] : 0.0;
        }
        for (int d = 0; d < D; ++d) m[d] *= sm[mp[d]];
      }
      if (dev < tol) break;
    }
    double g2 = 0.0;
    for (int d = 0; d < D; ++d)
      if (n[d] > 0) g2 += (double)n[d] * std::log((double)n[d] / m[d]);
    return 2.0 * g2;
  }
  // closed-form bound min_j 2 sum n log(n n(x_-j) / (n(x) n(x_-j, y)))
  double bound(const i64* n) {
    double best = 1e300;
    for (int j = 0; j < K; ++j) {
      std::fill(nmarg[j].begin(), nmarg[j].end(), 0.0);
      for (int d = 0; d < D; ++d) nmarg[j][mj[j][d]] += (double)n[d];
      double g = 0.0;
      for (int x = 0; x < NX; ++x) {
        const double nx = (double)(n[2 * x] + n[2 * x + 1]);
        if (nx <= 0) continue;
        const int q0 = mj[j][2 * x];
        const double nxm = nmarg[j][q0] + nmarg[j][q0 + 1];
        for (int y = 0; y < 2; ++y) {
          const double c = (double)n[2 * x + y];
          if (c > 0) g += c * std::log(c * nxm / (nx * nmarg[j][q0 + y]));
        }
      }
      best = std::min(best, 2.0 * g);
    }
    return best;
  }
  // Same bound with integer x log x lookups and early exit: true if some j gives a value
  // below cut (then the omnibus G2 is provably below cut). xl[n] = n ln n.
  const double* xl = nullptr;
  bool below_cut(const i64* n, double cut) {
    double s0 = 0.0;
    for (int d = 0; d < D; ++d) s0 += xl[n[d]];
    for (int x = 0; x < NX; ++x) s0 -= xl[n[2 * x] + n[2 * x + 1]];
    for (int j = 0; j < K; ++j) {
      std::fill(sm.begin(), sm.end(), 0.0);
      const int* mp = mj[j].data();
      for (int d = 0; d < D; ++d) sm[mp[d]] += (double)n[d];
      double g = s0;
      for (int q = 0; q < nm; q += 2) {
        const i64 a = (i64)sm[q], b = (i64)sm[q + 1];
        g += xl[a + b] - xl[a] - xl[b];
      }
      if (2.0 * g * (1 + 1e-9) + 1e-9 < cut) return true;
    }
    return false;
  }
  double mi_fast(const i64* n) {
    i64 N = 0, ny[2] = {0, 0};
    double g = 0.0;
    for (int d = 0; d < D; ++d) {
      N += n[d];
      ny[d & 1] += n[d];
      g += xl[n[d]];
    }
    for (int x = 0; x < NX; ++x) g -= xl[n[2 * x] + n[2 * x + 1]];
    g += xl[N] - xl[ny[0]] - xl[ny[1]];
    return 2.0 * g;
  }
  double mi(const i64* n) {
    double N = 0, ny[2] = {0, 0};
    for (int d = 0; d < D; ++d) {
      N += n[d];
      ny[d & 1] += n[d];
    }
    double g = 0.0;
    for (int x = 0; x < NX; ++x) {
      const double nx = (double)(n[2 * x] + n[2 * x + 1]);
      for (int y = 0; y < 2; ++y) {
        const double c = (double)n[2 * x + y];
        if (c > 0) g += c * std::log(c * N / (nx * ny[y]));
      }
    }
    return 2.0 * g;
  }
};

// Plain (one group) omnibus: k-way term of the c^k table given its (k-1)-way margins.
struct OmniPlain {
  int NX = 0, nm = 0, np2 = 0;
  std::vector<int> mj[4];               // x -> x_-j
  std::vector<std::array<int, 2>> prs;  // site pairs
  std::vector<std::vector<int>> mab;    // per pair: x -> x_-a-b
  std::vector<double> m, sm, nmarg[4], s2;
  const double* xl = nullptr;
  static int drop(int x, int j) {
    int pj = ipow(C, j);
    return (x / (pj * C)) * pj + x % pj;
  }
  void init() {
    NX = ipow(C, K);
    nm = ipow(C, K - 1);
    np2 = ipow(C, K - 2);
    for (int j = 0; j < K; ++j) {
      mj[j].resize(NX);
      for (int x = 0; x < NX; ++x) mj[j][x] = drop(x, j);
      nmarg[j].resize(nm);
    }
    for (int a = 0; a < K; ++a)
      for (int b = a + 1; b < K; ++b) {
        prs.push_back({a, b});
        std::vector<int> v(NX);
        for (int x = 0; x < NX; ++x) v[x] = drop(drop(x, b), a);
        mab.push_back(v);
      }
    m.resize(NX);
    sm.resize(nm);
    s2.resize(std::max(np2, 1));
  }
  double fit(const i64* n, int& iters) {
    for (int j = 0; j < K; ++j) {
      std::fill(nmarg[j].begin(), nmarg[j].end(), 0.0);
      for (int x = 0; x < NX; ++x) nmarg[j][mj[j][x]] += (double)n[x];
    }
    std::fill(m.begin(), m.end(), 1.0);
    iters = 0;
    for (int it = 0; it < 500; ++it) {
      ++iters;
      double dev = 0.0;
      for (int j = 0; j < K; ++j) {
        std::fill(sm.begin(), sm.end(), 0.0);
        const int* mp = mj[j].data();
        for (int x = 0; x < NX; ++x) sm[mp[x]] += m[x];
        for (int q = 0; q < nm; ++q) {
          dev = std::max(dev, std::fabs(sm[q] - nmarg[j][q]));
          sm[q] = sm[q] > 0 ? nmarg[j][q] / sm[q] : 0.0;
        }
        for (int x = 0; x < NX; ++x) m[x] *= sm[mp[x]];
      }
      if (dev < 1e-4) break;
    }
    double g2 = 0.0;
    for (int x = 0; x < NX; ++x)
      if (n[x] > 0) g2 += (double)n[x] * std::log((double)n[x] / m[x]);
    return 2.0 * g2;
  }
  // true if some decomposable sub-model [X_-a][X_-b] has G2 below cut (2 N I(X_a;X_b|rest))
  bool below_cut(const i64* n, double cut) {
    double s0 = 0.0;
    for (int x = 0; x < NX; ++x) s0 += xl[n[x]];
    for (std::size_t p = 0; p < prs.size(); ++p) {
      const int a = prs[p][0], b = prs[p][1];
      double g = s0;
      for (int jj = 0; jj < 2; ++jj) {
        const int j = jj ? b : a;
        std::fill(sm.begin(), sm.end(), 0.0);
        for (int x = 0; x < NX; ++x) sm[mj[j][x]] += (double)n[x];
        for (int q = 0; q < nm; ++q) g -= xl[(i64)sm[q]];
      }
      std::fill(s2.begin(), s2.end(), 0.0);
      for (int x = 0; x < NX; ++x) s2[mab[p][x]] += (double)n[x];
      for (int q = 0; q < np2; ++q) g += xl[(i64)s2[q]];
      if (2.0 * g * (1 + 1e-9) + 1e-9 < cut) return true;
    }
    return false;
  }
};

// Plain 1-df channel g2 with the engine's own functions (unidentifiable -> 0, then bounds).
static inline void chan_plain(const i64* cells, Stat& st, bool bound) {
  ++st.n_scored;
  if (bound) {
    double U = hgsse::g2_upper_bound(cells, K) * (1 + 1e-6) + 1e-9;
    if (!(U < G2CUT)) U = hgsse::g2_upper_bound_refined(cells, K) * (1 + 1e-6) + 1e-9;
    if (U < G2CUT) return;
  }
  const double g = hgsse::g2(cells, K).g2;
  st.best = std::max(st.best, g);
}

struct ChanScorer {
  hgsse::SampleStrata ss;
  hgsse::ContrastSolver solver;
  std::vector<i64> cells;  // [2][2^K]
  void init() {
    ss.size = {gsize[0], gsize[1]};
    ss.word_off = {(i64)woff[0], (i64)woff[1]};
    ss.n_words = {(i64)nwg[0], (i64)nwg[1]};
    ss.group = {0, 1};
    ss.n_groups = 2;
    ss.min_stratum_size = 20;
    cells.assign(2u << K, 0);
  }
  const double* xl = nullptr;
  // Closed-form screen for the 1-df contrast of a 2^K x 2 table (cells[g << K | x]):
  // true if min_j 2 N I(X_j ; Y | X_-j) < cut (decomposable sub-model of the contrast null).
  bool screen_below(double cut) const {
    const i64* c0 = cells.data();
    const i64* c1 = c0 + (1 << K);
    const int S = 1 << K;
    double s0 = 0.0;
    for (int x = 0; x < S; ++x) s0 += xl[c0[x]] + xl[c1[x]] - xl[c0[x] + c1[x]];
    for (int j = 0; j < K; ++j) {
      const int bit = 1 << j;
      double g = s0;
      for (int x = 0; x < S; ++x) {
        if (x & bit) continue;
        const i64 a = c0[x] + c0[x | bit], b = c1[x] + c1[x | bit];
        g += xl[a + b] - xl[a] - xl[b];
      }
      if (2.0 * g * (1 + 1e-9) + 1e-9 < cut) return true;
    }
    return false;
  }
  // cells already filled
  void score(Stat& st, bool bound, bool screen = false) {
    ++st.n_scored;
    if (screen && screen_below(G2CUT)) return;
    if (hgsse::ContrastSolver::n_groups_informative(cells.data(), ss, K) < 2) return;
    if (bound) {
      double U = hgsse::g2_stratified_upper_bound(cells.data(), 2, K, 20, false) * (1 + 1e-6) + 1e-9;
      if (!(U < G2CUT)) U = hgsse::g2_stratified_upper_bound(cells.data(), 2, K, 20, true) * (1 + 1e-6) + 1e-9;
      if (U < G2CUT) return;
      solver.prepare(cells.data(), ss, K);
      if (solver.g2_sum() * (1 + 1e-6) + 1e-9 < G2CUT) return;
      const double g = solver.finish(nullptr, false).g2_contrast;
      st.best = std::max(st.best, g);
      return;
    }
    const double g = solver.solve(cells.data(), ss, K, nullptr, false).g2_contrast;
    st.best = std::max(st.best, g);
  }
};

// ---------------------------------------------------------------- enumeration helpers
template <class F>
static void for_prefixes(int i, int depth, F&& f) {
  // prefixes (i, p1, ..., p_{depth-1}) with increasing indices, room for >= 1 more site
  int p[4];
  p[0] = i;
  if (depth == 1) {
    if (i + 1 < L) f(p);
    return;
  }
  if (depth == 2) {
    for (int a = i + 1; a + 1 < L; ++a) {
      p[1] = a;
      f(p);
    }
    return;
  }
  for (int a = i + 1; a + 2 < L; ++a)
    for (int b = a + 1; b + 1 < L; ++b) {
      p[1] = a;
      p[2] = b;
      f(p);
    }
}

// Convert A[y] (y digits in {0 = any, 1..C-1}) to cells (digits = levels) in place.
// digit j of index = (idx / C^j) % C.
// zero_lists[j] = the indices x whose digit j is 0 (precomputed; no divisions per tuple).
static std::vector<int> zero_lists[4];
static void init_zero_lists(int NX) {
  for (int j = 0, pj = 1; j < K; ++j, pj *= C) {
    zero_lists[j].clear();
    for (int x = 0; x < NX; ++x)
      if ((x / pj) % C == 0) zero_lists[j].push_back(x);
  }
}
static inline void any_to_cells(i64* A, int /*NX*/) {
  for (int j = 0, pj = 1; j < K; ++j, pj *= C) {
    const int* zl = zero_lists[j].data();
    const int nz = (int)zero_lists[j].size();
    if (C == 2) {
      for (int t = 0; t < nz; ++t) A[zl[t]] -= A[zl[t] + pj];
    } else if (C == 3) {
      for (int t = 0; t < nz; ++t) A[zl[t]] -= A[zl[t] + pj] + A[zl[t] + 2 * pj];
    } else {
      for (int t = 0; t < nz; ++t) {
        i64 s = 0;
        for (int v = 1; v < C; ++v) s += A[zl[t] + v * pj];
        A[zl[t]] -= s;
      }
    }
  }
}

// ---------------------------------------------------------------- main scan
int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr, "usage: %s FILE k MODE STAT THREADS [CUT] [L_USE]\n", argv[0]);
    return 2;
  }
  K = std::atoi(argv[2]);
  const std::string mode = argv[3], stat = argv[4];
  const int nt = std::atoi(argv[5]);
  if (argc > 6) G2CUT = std::atof(argv[6]);
  FILE* fp = std::fopen(argv[1], "rb");
  if (!fp) return 3;
  std::int32_t hdr[4];
  if (std::fread(hdr, 4, 4, fp) != 4) return 3;
  M = hdr[0];
  L = hdr[1];
  C = hdr[2];
  G = hdr[3];
  std::vector<std::uint8_t> grp(M), geno((std::size_t)L * M);
  if (std::fread(grp.data(), 1, M, fp) != (std::size_t)M) return 3;
  if (std::fread(geno.data(), 1, geno.size(), fp) != geno.size()) return 3;
  std::fclose(fp);
  const int Lfile = L;
  if (argc > 7) L = std::min(L, std::atoi(argv[7]));
  auto t_load0 = std::chrono::steady_clock::now();
  // group layout: samples of group g at words [woff[g], woff[g] + nwg[g]); pad 8 words slack
  gsize.assign(G, 0);
  for (int m = 0; m < M; ++m) gsize[grp[m]]++;
  woff.resize(G);
  nwg.resize(G);
  std::size_t w = 0;
  for (int g = 0; g < G; ++g) {
    woff[g] = w;
    nwg[g] = (gsize[g] + 63) / 64;
    w += nwg[g];
  }
  W = w + 8;
  std::vector<int> pos(M), cur(G, 0);
  for (int m = 0; m < M; ++m) pos[m] = (int)(woff[grp[m]] * 64) + cur[grp[m]]++;
  planes.assign((std::size_t)L * C * W, 0);
  for (int s = 0; s < L; ++s)
    for (int m = 0; m < M; ++m) {
      const int v = geno[(std::size_t)s * M + m];
      u64* p = &planes[((std::size_t)s * C + v) * W];
      p[pos[m] >> 6] |= u64{1} << (pos[m] & 63);
    }
  (void)Lfile;
  const int NX = ipow(C, K);
  const int Cm = C - 1;
  init_zero_lists(NX);

  auto t0 = std::chrono::steady_clock::now();
  // singles
  single_cnt.assign((std::size_t)L * C * G, 0);
  for (int s = 0; s < L; ++s)
    for (int v = 0; v < C; ++v)
      for (int g = 0; g < G; ++g) {
        u64 cnt = 0;
        const u64* p = plane(s, v);
        for (std::size_t q = woff[g]; q < woff[g] + nwg[g]; ++q) cnt += __builtin_popcountll(p[q]);
        single_cnt[((std::size_t)s * C + v) * G + g] = (std::uint16_t)cnt;
      }
  const bool use_pairs = (mode == "mono2" && K >= 3);
  if (use_pairs) {
    pair_cnt.assign((std::size_t)L * L * Cm * Cm * G, 0);
#pragma omp parallel for num_threads(nt) schedule(dynamic, 4)
    for (int i = 0; i < L; ++i)
      for (int j = i + 1; j < L; ++j)
        for (int a = 1; a < C; ++a)
          for (int b = 1; b < C; ++b) {
            const u64* pa = plane(i, a);
            const u64* pb = plane(j, b);
            for (int g = 0; g < G; ++g) {
              u64 cnt = 0;
              for (std::size_t q = woff[g]; q < woff[g] + nwg[g]; ++q)
                cnt += __builtin_popcountll(pa[q] & pb[q]);
              pair_cnt[(((std::size_t)i * L + j) * Cm * Cm + (a - 1) * Cm + (b - 1)) * G + g] =
                  (std::uint16_t)cnt;
            }
          }
  }
  auto t1 = std::chrono::steady_clock::now();

  // reductions per tuple per group (static accounting)
  long red_per_tuple = 0;
  if (mode == "engine") red_per_tuple = (C == 2 ? 1L : (long)NX) * (1L << (K - 1));
  else if (mode == "mono1") red_per_tuple = (long)Cm * (ipow(C, K - 1) - 1);
  else if (mode == "mono2") {
    if (K == 2) red_per_tuple = (long)Cm * Cm;
    else if (K == 3) red_per_tuple = (long)Cm * Cm * Cm;
    else red_per_tuple = (long)Cm * (3 * Cm * Cm + Cm * Cm * Cm);
  }

  std::vector<Stat> stats(nt);
  const bool want_chan = (stat == "chan" || stat == "chanb" || stat == "chans");
  const bool want_omni = (stat == "omni" || stat == "omnib");
  const bool want_mi = (stat == "mi");
  const bool want_chanp = (stat == "chanp" || stat == "chanpb");
  const bool want_omnip = (stat == "omnip" || stat == "omnipb");
  if ((want_chanp || want_omnip) && G != 1) {
    std::fprintf(stderr, "plain statistics need G = 1\n");
    return 4;
  }
  if ((want_chan || want_omni || want_mi) && G != 2) {
    std::fprintf(stderr, "statistics need G = 2\n");
    return 4;
  }
  u64 n_tuples_total = 0;
  std::vector<double> XL(M + 1, 0.0);
  for (int n = 1; n <= M; ++n) XL[n] = n * std::log((double)n);

#pragma omp parallel num_threads(nt) reduction(+ : n_tuples_total)
  {
    const int tid = omp_get_thread_num();
    Stat& st = stats[tid];
    ChanScorer cs;
    OmniPlain op;
    op.init();
    op.xl = XL.data();
    std::vector<i64> pc(1u << K);
    Omni om;
    if (G == 2) cs.init();
    cs.xl = XL.data();
    om.init();
    om.xl = XL.data();
    std::vector<i64> A((std::size_t)NX * G), cellsx((std::size_t)NX * 2);
    // marginal array for the channel derivation
    const int NF = ipow(C + 1, K);
    std::vector<i64> F((std::size_t)NF * 2);
    std::vector<int> x2f(NX), chT((std::size_t)NX << K);
    for (int x = 0; x < NX; ++x) {
      int y = 0;
      for (int j = 0, t = x, pf = 1; j < K; ++j, t /= C, pf *= (C + 1)) y += (t % C) * pf;
      x2f[x] = y;
      for (int T = 0; T < (1 << K); ++T) {
        int f = 0;
        for (int j = 0, t = x, pf = 1; j < K; ++j, t /= C, pf *= (C + 1))
          f += ((T >> j & 1) ? (t % C) : C) * pf;
        chT[((std::size_t)x << K) + T] = f;
      }
    }
    alignas(64) u64 acc[64];
    // ---- mono buffers: prefix monomials. A monomial = (subset S of prefix sites, levels).
    // index in "any" digit space over the K sites: digit j in {0 any, 1..C-1}.
    struct Mono {
      int idx;   // digit index over K sites (last site digit 0)
      int size;  // |S|
    };
    std::vector<Mono> pm;  // prefix monomials counted in the reduction (size >= smin)
    std::vector<Mono> pall;  // all prefix monomials (size >= 1), counted at prefix build
    const int smin = (mode == "mono2" && K >= 3) ? 2 : 1;
    for (int x = 1; x < ipow(C, K - 1); ++x) {
      int sz = 0;
      for (int j = 0, t = x; j < K - 1; ++j, t /= C) sz += (t % C) != 0;
      pall.push_back({x, sz});
      if (sz >= smin) pm.push_back({x, sz});
    }
    const int Rm = (int)pm.size(), Rmp = pad_R(std::max(Rm, 1));
    const int Rall = (int)pall.size();
    std::vector<u64> buf((W + 8) * std::max(Rmp, 8), 0), pbuf;
    std::vector<i64> pcount((std::size_t)Rall * G);
    std::vector<u64> tmp(W);
    // ---- engine buffers: per channel prefix, 2^(K-1) monomials
    const int H = 1 << (K - 1);
    const int Hp = pad_R(H);
    const int NQP = ipow(C, K - 1);
    // Binary data (C = 2): the engine has ONE channel per site (the level-0 channel is its
    // complement and is dropped), so one channel tuple per position tuple.
    const int q0 = (C == 2) ? NQP - 1 : 0, v0 = (C == 2) ? 1 : 0;
    std::vector<u64> ebuf((std::size_t)NQP * (W + 8) * Hp, 0);
    std::vector<i64> enp((std::size_t)NQP * G * H);
    std::vector<i64> ecells((std::size_t)NX * G * (1 << K));

#pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < L; ++i) {
      for_prefixes(i, K - 1, [&](const int* p) {
        const int last0 = p[K - 2] + 1;
        if (last0 >= L) return;
        if (mode == "engine") {
          // build NQP channel-prefix buffers
          for (int q = q0; q < NQP; ++q) {
            u64* bq = &ebuf[(std::size_t)q * (W + 8) * Hp];
            const u64* cp[3];
            for (int j = 0, t = q; j < K - 1; ++j, t /= C) cp[j] = plane(p[j], t % C);
            for (std::size_t ww = 0; ww < W; ++ww) {
              u64* row = bq + ww * Hp;
              row[0] = ~u64{0};
              for (int j = 0; j < K - 1; ++j) {
                const int lo = 1 << j;
                for (int T = 0; T < lo; ++T) row[T | lo] = row[T] & cp[j][ww];
              }
            }
            for (int g = 0; g < G; ++g) {
              u64 a2[8] = {};
              for (std::size_t ww = woff[g]; ww < woff[g] + nwg[g]; ++ww)
                for (int T = 0; T < H; ++T) a2[T] += __builtin_popcountll(bq[ww * Hp + T]);
              for (int T = 0; T < H; ++T) enp[((std::size_t)q * G + g) * H + T] = (i64)a2[T];
              enp[((std::size_t)q * G + g) * H + 0] = gsize[g];
            }
          }
          for (int l = last0; l < L; ++l) {
            ++n_tuples_total;
            for (int q = q0; q < NQP; ++q) {
              const u64* bq = &ebuf[(std::size_t)q * (W + 8) * Hp];
              for (int v = v0; v < C; ++v) {
                const u64* pv = plane(l, v);
                const int ch = q + v * NQP;  // channel tuple id (last digit most significant)
                for (int g = 0; g < G; ++g) {
                  reduce(bq, Hp, pv, woff[g], woff[g] + nwg[g], acc);
                  i64* n = &ecells[((std::size_t)ch * G + g) << K];
                  const i64* np = &enp[((std::size_t)q * G + g) * H];
                  for (int T = 0; T < H; ++T) {
                    n[T] = np[T];
                    n[H | T] = (i64)acc[T];
                  }
                  for (int j = 0; j < K; ++j) {
                    const int bit = 1 << j;
                    for (int T = 0; T < (1 << K); ++T)
                      if (!(T & bit)) n[T] -= n[T | bit];
                  }
                }
                if (want_chan) {
                  std::memcpy(cs.cells.data(), &ecells[((std::size_t)ch * G) << K],
                              sizeof(i64) * (2u << K));
                  cs.score(st, stat != "chan", stat == "chans");
                } else if (want_chanp) {
                  chan_plain(&ecells[((std::size_t)ch * G) << K], st, stat == "chanpb");
                } else {
                  st.checksum += (u64)ecells[((std::size_t)ch * G) << K];
                }
              }
            }
          }
          return;
        }
        // ---- mono modes: build prefix monomial planes (all prefix monomials, size >= 1)
        // Planes are built per monomial; those with size >= smin go into the reduction buffer.
        {
          int r = 0;
          for (int a = 0; a < Rall; ++a) {
            const int x = pall[a].idx;
            // AND of level planes
            bool first = true;
            for (int j = 0, t = x; j < K - 1; ++j, t /= C) {
              const int v = t % C;
              if (!v) continue;
              const u64* pv = plane(p[j], v);
              if (first) {
                std::memcpy(tmp.data(), pv, W * 8);
                first = false;
              } else {
                for (std::size_t ww = 0; ww < W; ++ww) tmp[ww] &= pv[ww];
              }
            }
            for (int g = 0; g < G; ++g) {
              u64 cnt = 0;
              for (std::size_t ww = woff[g]; ww < woff[g] + nwg[g]; ++ww)
                cnt += __builtin_popcountll(tmp[ww]);
              pcount[(std::size_t)a * G + g] = (i64)cnt;
            }
            if (pall[a].size >= smin) {
              for (std::size_t ww = 0; ww < W; ++ww) buf[ww * Rmp + r] = tmp[ww];
              ++r;
            }
          }
        }
        const int lastp = ipow(C, K - 1);  // digit weight of the last site
        for (int l = last0; l < L; ++l) {
          ++n_tuples_total;
          // A[x] for every "any"-digit index x over K sites, per group
          for (int g = 0; g < G; ++g) {
            i64* Ag = &A[(std::size_t)g * NX];
            Ag[0] = gsize[g];
            for (int a = 0; a < Rall; ++a) Ag[pall[a].idx] = pcount[(std::size_t)a * G + g];
          }
          for (int v = 1; v < C; ++v) {
            const u64* pv = plane(l, v);
            for (int g = 0; g < G; ++g) {
              i64* Ag = &A[(std::size_t)g * NX];
              Ag[v * lastp] = single_cnt[((std::size_t)l * C + v) * G + g];
              if (Rm > 0) {
                reduce(buf.data(), Rmp, pv, woff[g], woff[g] + nwg[g], acc);
                for (int r = 0; r < Rm; ++r) Ag[pm[r].idx + v * lastp] = (i64)acc[r];
              }
              if (smin == 2) {  // pair monomials {p_j, l} from the cache
                for (int j = 0, pj = 1; j < K - 1; ++j, pj *= C)
                  for (int a = 1; a < C; ++a)
                    Ag[a * pj + v * lastp] =
                        pair_cnt[(((std::size_t)p[j] * L + l) * Cm * Cm + (a - 1) * Cm + (v - 1)) * G + g];
              }
            }
          }
          for (int g = 0; g < G; ++g) any_to_cells(&A[(std::size_t)g * NX], NX);
          if (G == 2) {
            for (int x = 0; x < NX; ++x) {
              cellsx[2 * x] = A[x];
              cellsx[2 * x + 1] = A[NX + x];
            }
          }
          if (want_omnip) {
            ++st.n_scored;
            if (stat == "omnipb" && op.below_cut(A.data(), G2CUT)) continue;
            int it = 0;
            const double g2 = op.fit(A.data(), it);
            ++st.n_ipf;
            st.ipf_iters += it;
            st.best = std::max(st.best, g2);
            continue;
          }
          if (want_chanp) {
            // channel tables from the marginal array (group 0 only)
            i64* Fg = F.data();
            for (int y = 0; y < NF; ++y) Fg[y] = 0;
            for (int x = 0; x < NX; ++x) Fg[x2f[x]] = A[x];
            for (int j = 0, pj = 1; j < K; ++j, pj *= (C + 1))
              for (int y = 0; y < NF; ++y) {
                if ((y / pj) % (C + 1) != C) continue;
                i64 sacc = 0;
                for (int v = 0; v < C; ++v) sacc += Fg[y - (C - v) * pj];
                Fg[y] = sacc;
              }
            for (int ch = (C == 2 ? NX - 1 : 0); ch < NX; ++ch) {
              const int* fi = &chT[(std::size_t)ch << K];
              for (int T = 0; T < (1 << K); ++T) pc[T] = Fg[fi[T]];
              for (int j = 0; j < K; ++j) {
                const int bit = 1 << j;
                for (int T = 0; T < (1 << K); ++T)
                  if (!(T & bit)) pc[T] -= pc[T | bit];
              }
              chan_plain(pc.data(), st, stat == "chanpb");
            }
            continue;
          }
          if (want_omni) {
            ++st.n_scored;
            if (stat == "omnib" && om.below_cut(cellsx.data(), G2CUT)) continue;
            int it = 0;
            const double g2 = om.fit(cellsx.data(), it);
            ++st.n_ipf;
            st.ipf_iters += it;
            st.best = std::max(st.best, g2);
          } else if (want_mi) {
            ++st.n_scored;
            st.best = std::max(st.best, om.mi_fast(cellsx.data()));
          } else if (want_chan) {
            // Derive each one-hot channel table (bit j of the 2^K index = (x_j == ch_j)) from
            // all marginals of the full table: F has digits in {0..C-1, C = any}, size
            // (C+1)^K; n_T of channel tuple ch = F[ch_j for j in T, any elsewhere]; then the
            // engine's superset Moebius gives the 2^K cells.
            for (int g = 0; g < 2; ++g) {
              i64* Fg = &F[(std::size_t)g * NF];
              for (int y = 0; y < NF; ++y) Fg[y] = 0;
              for (int x = 0; x < NX; ++x) Fg[x2f[x]] = A[(std::size_t)g * NX + x];
              for (int j = 0, pj = 1; j < K; ++j, pj *= (C + 1))
                for (int y = 0; y < NF; ++y) {
                  if ((y / pj) % (C + 1) != C) continue;
                  i64 s = 0;
                  for (int v = 0; v < C; ++v) s += Fg[y - (C - v) * pj];
                  Fg[y] = s;
                }
            }
            for (int ch = (C == 2 ? NX - 1 : 0); ch < NX; ++ch) {
              const int* fi = &chT[(std::size_t)ch << K];
              for (int g = 0; g < 2; ++g) {
                i64* n = &cs.cells[(std::size_t)g << K];
                const i64* Fg = &F[(std::size_t)g * NF];
                for (int T = 0; T < (1 << K); ++T) n[T] = Fg[fi[T]];
                for (int j = 0; j < K; ++j) {
                  const int bit = 1 << j;
                  for (int T = 0; T < (1 << K); ++T)
                    if (!(T & bit)) n[T] -= n[T | bit];
                }
              }
              cs.score(st, stat != "chan", stat == "chans");
            }
          } else {
            st.checksum += (u64)A[0] + (u64)A[NX - 1];
          }
        }
      });
    }
  }
  auto t2 = std::chrono::steady_clock::now();
  Stat tot;
  for (auto& s : stats) {
    tot.best = std::max(tot.best, s.best);
    tot.n_scored += s.n_scored;
    tot.n_ipf += s.n_ipf;
    tot.ipf_iters += s.ipf_iters;
    tot.checksum += s.checksum;
  }
  const double pre = std::chrono::duration<double>(t1 - t0).count();
  const double scan = std::chrono::duration<double>(t2 - t1).count();
  const double load = std::chrono::duration<double>(t0 - t_load0).count();
  std::printf(
      "{\"M\": %d, \"L\": %d, \"c\": %d, \"G\": %d, \"k\": %d, \"mode\": \"%s\", \"stat\": \"%s\", "
      "\"threads\": %d, \"cut\": %g, \"n_tuples\": %llu, \"reductions_per_tuple_per_group\": %ld, "
      "\"t_planes\": %.4f, \"t_precompute\": %.4f, \"t_scan\": %.4f, \"tuples_per_s\": %.6g, "
      "\"best\": %.6g, \"n_scored\": %llu, \"n_ipf\": %llu, \"mean_ipf_iters\": %.3f, "
      "\"checksum\": %llu}\n",
      M, L, C, G, K, mode.c_str(), stat.c_str(), nt, G2CUT, (unsigned long long)n_tuples_total,
      red_per_tuple, load, pre, scan, (double)n_tuples_total / (pre + scan), tot.best,
      (unsigned long long)tot.n_scored, (unsigned long long)tot.n_ipf,
      tot.n_ipf ? (double)tot.ipf_iters / tot.n_ipf : 0.0, (unsigned long long)tot.checksum);
  return 0;
}
