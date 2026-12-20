// Standalone prototype (not engine code) of enumeration pruning for window(k, W).
//
// Counting follows the engine's CPU fast path (src/core/counts.hpp, PrefixKernel): a
// word-major buffer of the 2^(K-1) prefix AND-monomials, rebuilt incrementally from the first
// changed prefix site; per candidate, 2^(K-1) AND+popcount sweeps of the last column against
// the buffer, superset Moebius to the 2^K table, unidentifiable test.
//
// Modes (all produce identical n_evaluated, n_unidentifiable and a checksum over the tables of
// the identifiable candidates):
//   0 base     no skipping (what the engine does today)
//   1 prefix   after extending the prefix by site j (j >= 1), Moebius the (j+1)-site prefix
//              monomials to its table; if a cell is empty, every candidate below is
//              unidentifiable: count them without building or sweeping anything
//   2 +pairs   mode 1, plus a precomputed "pair-empty" bit per (column, column) pair within
//              the window (the 2x2 table has an empty cell); a last column whose pair with
//              any prefix column is empty is unidentifiable and is not swept. The pair
//              precompute is included in the timing.
// Single thread.
//
// input (little endian): int64 M, nw, L, n_cols; int64 locus[n_cols] (sorted; valid columns
// only); uint64 words[n_cols][nw].
// usage: proto_prune FILE K W REPS
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using u64 = std::uint64_t;
using i64 = std::int64_t;

struct Data {
  i64 M, nw, L, n;
  std::vector<i64> locus;
  std::vector<u64> w;
  std::vector<i64> first, last;  // per locus: column range [first, last)
  const u64* col(i64 c) const { return w.data() + c * nw; }
};

template <int K>
struct Scanner {
  static constexpr int H = 1 << (K - 1);
  const Data& d;
  int W, mode;
  std::vector<u64> buf;
  i64 np[H];
  std::vector<std::uint8_t> pe;  // pair-empty: pe[c * span + (c2 - first[locus[c]+1])]
  i64 span = 0;
  i64 n_eval = 0, n_unid = 0, n_skip_prefix = 0, n_skip_pair = 0, n_sweeps = 0, checksum = 0;
  Scanner(const Data& d_, int W_, int m) : d(d_), W(W_), mode(m), buf(H * d_.nw) {
    for (i64 w = 0; w < d.nw; ++w) buf[w * H] = ~u64{0};
    np[0] = d.M;
  }

  static bool unid(const i64* c) {
    bool zp = false, zm = false;
    for (int x = 0; x < (1 << K); ++x)
      if (c[x] == 0) {
        if (((K - std::popcount(unsigned(x))) & 1) == 0) zp = true; else zm = true;
      }
    return zp && zm;
  }

  void build_pairs() {
    // max columns in loci (l, l+W]
    for (i64 l = 0; l < d.L; ++l) {
      const i64 hi = std::min<i64>(l + W, d.L - 1);
      if (l + 1 <= hi) span = std::max(span, d.last[hi] - d.first[l + 1]);
    }
    pe.assign(d.n * std::max<i64>(span, 1), 0);
    for (i64 c = 0; c < d.n; ++c) {
      const i64 l = d.locus[c];
      const i64 hi = std::min<i64>(l + W, d.L - 1);
      if (l + 1 > hi) continue;
      const i64 c0 = d.first[l + 1], c1 = d.last[hi];
      const u64* a = d.col(c);
      i64 pa = 0;
      for (i64 w = 0; w < d.nw; ++w) pa += std::popcount(a[w]);
      for (i64 c2 = c0; c2 < c1; ++c2) {
        const u64* b = d.col(c2);
        i64 pb = 0, ab = 0;
        for (i64 w = 0; w < d.nw; ++w) { pb += std::popcount(b[w]); ab += std::popcount(a[w] & b[w]); }
        const i64 n11 = ab, n10 = pa - ab, n01 = pb - ab, n00 = d.M - pa - pb + ab;
        pe[c * span + (c2 - c0)] = (n11 == 0 || n10 == 0 || n01 == 0 || n00 == 0);
      }
    }
  }
  bool pair_empty(i64 a, i64 b) const {  // a before b
    return pe[a * span + (b - d.first[d.locus[a] + 1])];
  }

  // extend the prefix buffer by site j with column c; returns true if the (j+1)-site prefix
  // table has an empty cell (only computed in modes >= 1)
  bool extend(int j, i64 c) {
    const int lo = 1 << j;
    i64 acc[H] = {};
    const u64* v = d.col(c);
    for (i64 w = 0; w < d.nw; ++w) {
      u64* row = buf.data() + w * H;
      const u64 vw = v[w];
      for (int T = 0; T < lo; ++T) {
        row[T | lo] = row[T] & vw;
        acc[T] += std::popcount(row[T | lo]);
      }
    }
    for (int T = 0; T < lo; ++T) np[T | lo] = acc[T];
    if (mode == 0 || j == 0) return false;
    const int S = lo << 1;
    i64 t[H];
    for (int T = 0; T < S; ++T) t[T] = np[T];
    for (int b = 0; b <= j; ++b)
      for (int T = 0; T < S; ++T)
        if (!(T & (1 << b))) t[T] -= t[T | (1 << b)];
    for (int T = 0; T < S; ++T)
      if (t[T] == 0) return true;
    return false;
  }

  void last_site(const i64* pcols, i64 c0, i64 c1) {
    for (i64 lc = c0; lc < c1; ++lc) {
      ++n_eval;
      if (mode == 2 && K >= 3) {  // K = 2: the pair is the whole table
        bool e = false;
        for (int j = 0; j < K - 1 && !e; ++j) e = pair_empty(pcols[j], lc);
        if (e) { ++n_unid; ++n_skip_pair; continue; }
      }
      ++n_sweeps;
      const u64* v = d.col(lc);
      i64 acc[H] = {};
      for (i64 w = 0; w < d.nw; ++w) {
        const u64 vw = v[w];
        const u64* row = buf.data() + w * H;
        for (int T = 0; T < H; ++T) acc[T] += std::popcount(row[T] & vw);
      }
      i64 n[1 << K];
      for (int T = 0; T < H; ++T) { n[T] = np[T]; n[H | T] = acc[T]; }
      for (int j = 0; j < K; ++j)
        for (int T = 0; T < (1 << K); ++T)
          if (!(T & (1 << j))) n[T] -= n[T | (1 << j)];
      if (unid(n)) ++n_unid; else checksum += n[(1 << K) - 1] * 1315423911LL + n[0];
    }
  }

  // number of candidates below a prefix whose last chosen site is at locus l (depth sites
  // chosen, anchor a): counted by a cheap integer walk (no popcounts)
  i64 count_below(int depth, i64 l, i64 anchor) const {
    if (depth == K) return 1;
    i64 s = 0;
    for (i64 l2 = l + 1; l2 < d.L && l2 - anchor <= W - (K - 1 - depth); ++l2)
      s += (d.last[l2] - d.first[l2]) * count_below(depth + 1, l2, anchor);
    return s;
  }

  void rec(int depth, i64* pcols, i64 anchor) {
    if (depth == K - 1) {
      const i64 l0 = d.locus[pcols[K - 2]] + 1, l1 = std::min<i64>(anchor + W, d.L - 1);
      if (l0 <= l1) last_site(pcols, d.first[l0], d.last[l1]);
      return;
    }
    const i64 lo = depth == 0 ? 0 : d.locus[pcols[depth - 1]] + 1;
    for (i64 l = lo; l < d.L; ++l) {
      const i64 a = depth == 0 ? l : anchor;
      if (l - a > W - (K - 1 - depth)) break;
      for (i64 c = d.first[l]; c < d.last[l]; ++c) {
        pcols[depth] = c;
        if (extend(depth, c)) {
          const i64 nb = count_below(depth + 1, l, a);
          n_eval += nb; n_unid += nb; n_skip_prefix += nb;
          continue;
        }
        rec(depth + 1, pcols, a);
      }
    }
  }
  void run() {
    if (mode == 2 && K >= 3) build_pairs();
    i64 pcols[K];
    rec(0, pcols, 0);
  }
};

template <int K>
void bench(const Data& d, int W, int reps) {
  double t[3] = {1e30, 1e30, 1e30};
  i64 ev[3], un[3], ck[3], sp[3], sq[3], sw[3];
  for (int r = 0; r < reps; ++r)
    for (int m = 0; m < 3; ++m) {
      Scanner<K> s(d, W, m);
      auto t0 = std::chrono::steady_clock::now();
      s.run();
      double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      t[m] = std::min(t[m], dt);
      ev[m] = s.n_eval; un[m] = s.n_unid; ck[m] = s.checksum;
      sp[m] = s.n_skip_prefix; sq[m] = s.n_skip_pair; sw[m] = s.n_sweeps;
    }
  const bool same = ev[0] == ev[1] && ev[0] == ev[2] && un[0] == un[1] && un[0] == un[2] &&
                    ck[0] == ck[1] && ck[0] == ck[2];
  std::printf("{\"K\": %d, \"W\": %d, \"n_eval\": %lld, \"n_unid\": %lld, "
              "\"skip_prefix\": %lld, \"skip_pair\": %lld, \"sweeps_base\": %lld, "
              "\"sweeps_prefix\": %lld, \"sweeps_pairs\": %lld, \"t_base\": %.6f, "
              "\"t_prefix\": %.6f, \"t_pairs\": %.6f, \"identical\": %s}\n",
              K, W, (long long)ev[0], (long long)un[0], (long long)sp[2], (long long)sq[2],
              (long long)sw[0], (long long)sw[1], (long long)sw[2], t[0], t[1], t[2],
              same ? "true" : "false");
}

int main(int argc, char** argv) {
  if (argc < 5) { std::fprintf(stderr, "usage: %s FILE K W REPS\n", argv[0]); return 2; }
  FILE* f = std::fopen(argv[1], "rb");
  if (!f) return 3;
  Data d;
  i64 hdr[4];
  if (std::fread(hdr, 8, 4, f) != 4) return 3;
  d.M = hdr[0]; d.nw = hdr[1]; d.L = hdr[2]; d.n = hdr[3];
  d.locus.resize(d.n);
  d.w.resize(d.n * d.nw);
  if (std::fread(d.locus.data(), 8, d.n, f) != size_t(d.n)) return 3;
  if (std::fread(d.w.data(), 8, d.n * d.nw, f) != size_t(d.n * d.nw)) return 3;
  std::fclose(f);
  d.first.assign(d.L, 0); d.last.assign(d.L, 0);
  { i64 c = 0;
    for (i64 l = 0; l < d.L; ++l) { d.first[l] = c; while (c < d.n && d.locus[c] == l) ++c; d.last[l] = c; } }
  const int K = std::atoi(argv[2]), W = std::atoi(argv[3]), reps = std::atoi(argv[4]);
  switch (K) {
    case 2: bench<2>(d, W, reps); break;
    case 3: bench<3>(d, W, reps); break;
    case 4: bench<4>(d, W, reps); break;
    case 5: bench<5>(d, W, reps); break;
    case 6: bench<6>(d, W, reps); break;
    default: return 2;
  }
  return 0;
}
