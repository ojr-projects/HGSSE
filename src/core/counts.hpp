// AND-monomial counting and superset Möbius inversion to the 2^k cell table (spec §4.1, D4).
//
//   n_T = popcount(AND_{j in T} v_j) for every subset bitmask T of {0..k-1}, n_0 = M.
//   c_x = sum_{T ⊇ x} (-1)^{|T|-|x|} n_T   (in place: for each bit j, for each T without j,
//                                             n[T] -= n[T | 1<<j]).
// Counts are exact int64. No complements are ever formed, so the zero padding bits of the
// BitMatrix (samples >= M) never contribute.
//
// Two layers:
//   * generic (runtime k) helpers used by the simple scan path and by host-side rescoring;
//   * PrefixKernel<K>, the optimised kernel used by the fast scan path: the 2^(K-1) AND
//     monomials of the first K-1 columns are kept in a buffer (rebuilt incrementally when a
//     prefix column changes) together with their popcounts, so each candidate only needs the
//     2^(K-1) words-long AND+popcount reductions that involve the last column.
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/bitmatrix.hpp"

#if defined(__AVX512F__) && defined(__AVX512VPOPCNTDQ__)
#include <immintrin.h>
#define HGSSE_AVX512_POPCNT 1
#else
#define HGSSE_AVX512_POPCNT 0
#endif

namespace hgsse {

// Sum of popcount(a[w] & b[w]) over w < nw.
inline std::int64_t and_popcount(const std::uint64_t* __restrict a,
                                 const std::uint64_t* __restrict b, std::size_t nw) noexcept {
  std::uint64_t s = 0;
  for (std::size_t w = 0; w < nw; ++w) s += static_cast<std::uint64_t>(std::popcount(a[w] & b[w]));
  return static_cast<std::int64_t>(s);
}

inline std::int64_t popcount_words(const std::uint64_t* __restrict a, std::size_t nw) noexcept {
  std::uint64_t s = 0;
  for (std::size_t w = 0; w < nw; ++w) s += static_cast<std::uint64_t>(std::popcount(a[w]));
  return static_cast<std::int64_t>(s);
}

inline std::int64_t xor_popcount(const std::uint64_t* __restrict a,
                                 const std::uint64_t* __restrict b, std::size_t nw) noexcept {
  std::uint64_t s = 0;
  for (std::size_t w = 0; w < nw; ++w) s += static_cast<std::uint64_t>(std::popcount(a[w] ^ b[w]));
  return static_cast<std::int64_t>(s);
}

// In-place superset Möbius inversion of a length-2^k array (n_T -> c_x).
inline void mobius_superset(std::int64_t* a, int k) noexcept {
  const int size = 1 << k;
  for (int j = 0; j < k; ++j) {
    const int bit = 1 << j;
    for (int T = 0; T < size; ++T)
      if (!(T & bit)) a[T] -= a[T | bit];
  }
}

// Same, with k known at compile time (branch-free butterflies; fully unrolled).
template <int K>
inline void mobius_superset_k(std::int64_t* a) noexcept {
  constexpr int size = 1 << K;
  for (int j = 0; j < K; ++j) {
    const int bit = 1 << j;
    for (int base = 0; base < size; base += 2 * bit)
      for (int t = base; t < base + bit; ++t) a[t] -= a[t + bit];
  }
}

// In-place inverse (c_x -> n_T): n_T = sum_{x ⊇ T} c_x.
inline void zeta_superset(std::int64_t* a, int k) noexcept {
  const int size = 1 << k;
  for (int j = 0; j < k; ++j) {
    const int bit = 1 << j;
    for (int T = 0; T < size; ++T)
      if (!(T & bit)) a[T] += a[T | bit];
  }
}

// Straightforward AND-monomial counts: one AND-chain + popcount per subset T.
// cols[j] points at column j's words; nw = words to scan (>= ceil(M/64)); n has 2^k entries.
inline void and_monomials(const std::uint64_t* const* cols, int k, std::size_t nw,
                          std::int64_t M, std::int64_t* n) {
  n[0] = M;
  for (int T = 1; T < (1 << k); ++T) {
    std::uint64_t s = 0;
    for (std::size_t w = 0; w < nw; ++w) {
      std::uint64_t acc = ~std::uint64_t{0};
      for (int j = 0; j < k; ++j)
        if (T >> j & 1) acc &= cols[j][w];
      s += static_cast<std::uint64_t>(std::popcount(acc));
    }
    n[T] = static_cast<std::int64_t>(s);
  }
}

// Exact cell table of the given columns of a BitMatrix (column indices, sites in order).
inline void cell_table(const BitMatrix& bm, const std::int64_t* col_idx, int k,
                       std::int64_t* cells) {
  const std::uint64_t* cols[16];
  for (int j = 0; j < k; ++j) cols[j] = bm.col(static_cast<std::size_t>(col_idx[j]));
  and_monomials(cols, k, bm.used_words(), static_cast<std::int64_t>(bm.M()), cells);
  mobius_superset(cells, k);
}

// ---------------------------------------------------------------------------
// Optimised prefix kernel (fast scan path)
// ---------------------------------------------------------------------------
// Buffer layout (word-major): buf[w * H + T] = word w of AND_{j in T} prefix_col_j for
// T < H = 2^(K-1) (T = 0: all ones). Per candidate, the H AND+popcount reductions against
// the last column are done together, word by word, so the H per-T accumulators live in
// vector registers (AVX-512 VPOPCNTDQ via auto-vectorisation with -march=native; plain
// popcount elsewhere) and no horizontal reductions are needed.
// n_prefix[T] = popcount of AND_{j in T} prefix_col_j (n_prefix[0] = M).
template <int K>
class PrefixKernel {
 public:
  static constexpr int H = 1 << (K - 1);

  // nw: words to scan (>= ceil(M/64)); rounded up to a multiple of 8/H (for H < 8), so
  // every column must have at least that many readable words (BitMatrix::W64 always does;
  // the extra words are zero padding).
  static constexpr std::size_t round_words(std::size_t nw) noexcept {
    constexpr std::size_t G = H < 8 ? static_cast<std::size_t>(8 / H) : 1;
    return (nw + G - 1) / G * G;
  }

  PrefixKernel(std::size_t nw, std::int64_t M)
      : nw_(round_words(nw)), M_(M), buf_(static_cast<std::size_t>(H) * round_words(nw)) {
    for (std::size_t w = 0; w < nw_; ++w) buf_[w * H] = ~std::uint64_t{0};
    n_prefix_[0] = M_;
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
  }

  // Set prefix columns (column ids and word pointers for sites 0..K-2). Only the part of
  // the buffer depending on the first changed site is rebuilt.
  void set_prefix(const std::int64_t* col_ids, const std::uint64_t* const* col_ptrs) {
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    if (j0 == K - 1) return;
    for (int j = j0; j < K - 1; ++j) cur_[j] = col_ids[j];
    std::uint64_t* __restrict buf = buf_.data();
    for (std::size_t w = 0; w < nw_; ++w) {
      std::uint64_t* row = buf + w * H;
      for (int j = j0; j < K - 1; ++j) {
        const std::uint64_t vw = col_ptrs[j][w];
        const int lo = 1 << j;
        for (int T = 0; T < lo; ++T) row[T | lo] = row[T] & vw;
      }
    }
    const int from = 1 << j0;
    std::uint64_t acc[H] = {};
    for (std::size_t w = 0; w < nw_; ++w) {
      const std::uint64_t* row = buf + w * H;
      for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T]));
    }
    for (int T = from; T < H; ++T) n_prefix_[T] = static_cast<std::int64_t>(acc[T]);
  }

  // M18 pruning variant of set_prefix (never mixed with set_prefix on one kernel). Returns
  // the first dead depth d -- every extension of the columns of sites 0..d is
  // unidentifiable, because the (d+1)-site table of sites 0..d has an empty cell or (d >= 1)
  // pair_dead(d) holds (a pair (i, d), i < d, with an empty 2x2 cell) -- or -1 (the whole
  // prefix is built, with the same values as set_prefix). After a return d the buffer is valid
  // for sites < d only; a later call whose sites 0..d are unchanged returns d at once.
  // The sites from the first changed one are built in one pass with set_prefix's code (the
  // pair rule is only lookups, so it is evaluated first and limits the build); the tables
  // are then checked from the prefix counts.
  // M18: forget which prefix is built (set_prefix and set_prefix_checked keep different
  // memo states; a scanner that switches between them calls this at each switch).
  void invalidate() noexcept {
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
    dead_ = -1;
  }

  template <class PairDead>
  int set_prefix_checked(const std::int64_t* col_ids, const std::uint64_t* const* col_ptrs,
                         PairDead&& pair_dead) {
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    if (dead_ >= 0) {
      if (j0 > dead_) return dead_;
      dead_ = -1;
    }
    if (j0 == K - 1) return -1;
    int jend = K - 1, pair_at = -1;
    for (int j = j0 > 0 ? j0 : 1; j < K - 1; ++j)
      if (pair_dead(j)) {
        pair_at = j;
        jend = j;
        break;
      }
    for (int j = j0; j < K - 1; ++j) cur_[j] = col_ids[j];
    if (jend > j0) build(j0, jend, col_ptrs);
    for (int j = j0; j < jend; ++j) {
      // table of sites 0..j: superset Moebius of n_prefix_[0 .. 2^(j+1))
      std::int64_t t[H < 2 ? 2 : H];
      const int S = 2 << j;
      for (int T = 0; T < S; ++T) t[T] = n_prefix_[T];
      for (int b = 0; b <= j; ++b) {
        const int bit = 1 << b;
        for (int T = 0; T < S; ++T)
          if (!(T & bit)) t[T] -= t[T | bit];
      }
      bool empty = false;
      for (int T = 0; T < S; ++T) empty = empty || t[T] == 0;
      if (empty) return mark_dead(j);
    }
    return pair_at >= 0 ? mark_dead(pair_at) : -1;
  }

  // acc[T] = popcount(AND_{j in T} prefix_j & v) for T < H.
  void last_counts(const std::uint64_t* __restrict v, std::uint64_t* acc) const {
    const std::uint64_t* __restrict buf = buf_.data();
#if HGSSE_AVX512_POPCNT
    if constexpr (H >= 8) {
      constexpr int R = H / 8;
      __m512i a[R];
      for (int r = 0; r < R; ++r) a[r] = _mm512_setzero_si512();
      for (std::size_t w = 0; w < nw_; ++w) {
        const __m512i vw = _mm512_set1_epi64(static_cast<long long>(v[w]));
        const std::uint64_t* row = buf + w * H;
        for (int r = 0; r < R; ++r)
          a[r] = _mm512_add_epi64(a[r], _mm512_popcnt_epi64(_mm512_and_si512(
                                            _mm512_loadu_si512(row + 8 * r), vw)));
      }
      for (int r = 0; r < R; ++r) _mm512_storeu_si512(acc + 8 * r, a[r]);
    } else {
      // G = 8/H words per vector: lane l holds word (w + l/H), subset (l % H).
      constexpr int G = 8 / H;
      alignas(64) long long idx_arr[8];
      for (int l = 0; l < 8; ++l) idx_arr[l] = l / H;
      const __m512i idx = _mm512_load_si512(idx_arr);
      __m512i a = _mm512_setzero_si512();
      for (std::size_t w = 0; w < nw_; w += G) {
        const __m512i vv = _mm512_maskz_loadu_epi64(static_cast<__mmask8>((1u << G) - 1), v + w);
        const __m512i vw = _mm512_permutexvar_epi64(idx, vv);
        a = _mm512_add_epi64(a, _mm512_popcnt_epi64(_mm512_and_si512(
                                    _mm512_loadu_si512(buf + w * H), vw)));
      }
      alignas(64) std::uint64_t t[8];
      _mm512_store_si512(t, a);
      for (int T = 0; T < H; ++T) {
        std::uint64_t s = 0;
        for (int g = 0; g < G; ++g) s += t[g * H + T];
        acc[T] = s;
      }
    }
#else
    for (int T = 0; T < H; ++T) acc[T] = 0;
    for (std::size_t w = 0; w < nw_; ++w) {
      const std::uint64_t vw = v[w];
      const std::uint64_t* row = buf + w * H;
      for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T] & vw));
    }
#endif
  }

  // Full monomial vector n[0..2^K) for the current prefix plus last column v whose
  // popcount is pop_v.
  void monomials(const std::uint64_t* __restrict v, std::int64_t pop_v, std::int64_t* n) const {
    alignas(64) std::uint64_t acc[H < 8 ? 8 : H];
    last_counts(v, acc);
    for (int T = 0; T < H; ++T) {
      n[T] = n_prefix_[T];
      n[H | T] = static_cast<std::int64_t>(acc[T]);
    }
    n[H] = pop_v;
  }

  void cells(const std::uint64_t* v, std::int64_t pop_v, std::int64_t* c) const {
    monomials(v, pop_v, c);
    mobius_superset_k<K>(c);
  }

 private:
  // Rebuild sites [j0, j1) of the AND buffer and the prefix counts n_prefix_[2^j0, 2^j1)
  // (set_prefix's code for a site range; used by set_prefix_checked).
  void build(int j0, int j1, const std::uint64_t* const* col_ptrs) {
    std::uint64_t* __restrict buf = buf_.data();
    for (std::size_t w = 0; w < nw_; ++w) {
      std::uint64_t* row = buf + w * H;
      for (int j = j0; j < j1; ++j) {
        const std::uint64_t vw = col_ptrs[j][w];
        const int lo = 1 << j;
        for (int T = 0; T < lo; ++T) row[T | lo] = row[T] & vw;
      }
    }
    const int from = 1 << j0, to = 1 << j1;
    std::uint64_t acc[H] = {};
    for (std::size_t w = 0; w < nw_; ++w) {
      const std::uint64_t* row = buf + w * H;
      for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T]));
    }
    for (int T = from; T < to; ++T) n_prefix_[T] = static_cast<std::int64_t>(acc[T]);
  }

  int mark_dead(int j) {
    dead_ = j;
    for (int i = j + 1; i < K - 1; ++i) cur_[i] = -1;
    return j;
  }

  std::size_t nw_;
  std::int64_t M_;
  std::vector<std::uint64_t> buf_;
  std::int64_t n_prefix_[H];
  std::int64_t cur_[K > 1 ? K - 1 : 1];
  int dead_ = -1;
};

// XOR prefix (parity metric): row j = XOR of prefix columns 0..j.
template <int K>
class XorPrefix {
 public:
  explicit XorPrefix(std::size_t nw) : nw_(nw), buf_(static_cast<std::size_t>(K - 1) * nw) {
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
  }
  void set_prefix(const std::int64_t* col_ids, const std::uint64_t* const* col_ptrs) {
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    for (int j = j0; j < K - 1; ++j) {
      cur_[j] = col_ids[j];
      std::uint64_t* __restrict dst = &buf_[static_cast<std::size_t>(j) * nw_];
      const std::uint64_t* __restrict v = col_ptrs[j];
      if (j == 0) {
        for (std::size_t w = 0; w < nw_; ++w) dst[w] = v[w];
      } else {
        const std::uint64_t* __restrict src = &buf_[static_cast<std::size_t>(j - 1) * nw_];
        for (std::size_t w = 0; w < nw_; ++w) dst[w] = src[w] ^ v[w];
      }
    }
  }
  // popcount(XOR of all K columns).
  std::int64_t xor_count(const std::uint64_t* v) const {
    return xor_popcount(&buf_[static_cast<std::size_t>(K - 2) * nw_], v, nw_);
  }

 private:
  std::size_t nw_;
  std::vector<std::uint64_t> buf_;
  std::int64_t cur_[K > 1 ? K - 1 : 1];
};

}  // namespace hgsse
