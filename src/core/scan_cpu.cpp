#include "core/scan_cpu.hpp"

#include <omp.h>

#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>

#include "core/counts.hpp"

namespace hgsse {

namespace {

struct ThreadState {
  TopK top;
  std::vector<std::int64_t> hist;
  std::uint64_t n_eval = 0;
  std::uint64_t n_skip = 0;
  std::uint64_t n_bound = 0;
  ThreadState(const ScanSpec& spec)
      : top(spec.top_k, spec.has_min_score, spec.min_score),
        hist(spec.histogram ? kHistBins : 0, 0) {}
};

struct ScanContext {
  const BitMatrix& bits;
  const Topology& topo;
  const ScanSpec& spec;
  RankLayout lay;
  std::int64_t c;
  int k;
  std::size_t nw;
  std::int64_t M;
  const std::uint8_t* valid;            // n_cols bytes, never null
  const std::int64_t* colpop;           // n_cols popcounts
};

inline void record(ThreadState& st, const ScanContext& cx, double score, double hv,
                   std::uint64_t rank, const std::int64_t* loci, const std::int64_t* cols) {
  ++st.n_eval;
  if (cx.spec.histogram) ++st.hist[static_cast<std::size_t>(hist_bin(hv))];
  if (st.top.accepts(score, rank)) {
    Hit h;
    h.rank = rank;
    h.score = score;
    for (int j = 0; j < cx.k; ++j) {
      h.loci[j] = loci[j];
      h.cols[j] = cols[j];
    }
    st.top.push(h);
  }
}

// ---------------------------------------------------------------------------
// Simple path: walk the rank space of anchor a1, decode every placement by division,
// count every candidate with the generic AND-monomial code.
// ---------------------------------------------------------------------------
void simple_anchor(const ScanContext& cx, ThreadState& st, std::int64_t a1) {
  const std::uint64_t nq = cx.lay.nq;
  const std::uint64_t lo = static_cast<std::uint64_t>(a1) * cx.lay.per_anchor;
  const std::uint64_t hi = lo + cx.lay.per_anchor;
  const int k = cx.k;
  const std::uint64_t c = static_cast<std::uint64_t>(cx.c);
  std::int64_t loci[kMaxK], cols[kMaxK], cells[64];
  for (std::uint64_t base = lo; base < hi; base += nq) {
    if (!cx.topo.decode(cx.lay, base, loci, nullptr)) continue;
    for (std::uint64_t q = 0; q < nq; ++q) {
      std::uint64_t qq = q;
      bool ok = true;
      for (int j = k - 1; j >= 0; --j) {
        cols[j] = loci[j] * cx.c + static_cast<std::int64_t>(qq % c);
        qq /= c;
        ok = ok && cx.valid[cols[j]];
      }
      if (!ok) {
        ++st.n_skip;
        continue;
      }
      const Score s = score_columns(cx.bits, cols, k, cx.spec.metric, cells);
      record(st, cx, s.score, s.hist_value, base + q, loci, cols);
    }
  }
}

// ---------------------------------------------------------------------------
// Fast path: enumerate placements without divisions, group consecutive placements that
// share their first K-1 loci, and for every prefix channel combo reuse the prefix AND
// monomials (and their popcounts) across all last sites / last channels of the group.
// ---------------------------------------------------------------------------
template <int K>
class FastScanner {
 public:
  FastScanner(const ScanContext& cx, ThreadState& st)
      : cx_(cx), st_(st), kern_(cx.nw, cx.M), xk_(cx.nw) {
    nqp_ = 1;
    for (int j = 0; j < K - 1; ++j) nqp_ *= static_cast<std::uint64_t>(cx.c);
    bound_ = cx.spec.metric == Metric::g2 && cx.spec.g2_bound_skip && !cx.spec.histogram;
    // Absolute rounding of the computed g2 is ~ M * eps; keep a generous margin.
    margin_ = 1e-11 * static_cast<double>(cx.M);
  }

  void anchor(std::int64_t a1) {
    group_.clear();
    cx_.topo.for_each_placement(cx_.lay, a1, [&](const Placement& pl) {
      if (!group_.empty()) {
        bool same = true;
        for (int j = 0; j < K - 1; ++j) same = same && (pl.loci[j] == prefix_[j]);
        if (!same) {
          flush();
          group_.clear();
        }
      }
      if (group_.empty())
        for (int j = 0; j < K - 1; ++j) prefix_[j] = pl.loci[j];
      group_.push_back(Item{pl.base, pl.loci[K - 1]});
    });
    if (!group_.empty()) flush();
  }

 private:
  struct Item {
    std::uint64_t base;
    std::int64_t last;
  };

  void flush() {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    const Metric metric = cx_.spec.metric;
    std::int64_t pcols[K], loci[K], cells[1 << K];
    const std::uint64_t* ptrs[K];
    for (int j = 0; j < K - 1; ++j) loci[j] = prefix_[j];
    const std::uint64_t gsize = group_.size();
    for (std::uint64_t qp = 0; qp < nqp_; ++qp) {
      std::uint64_t qq = qp;
      bool ok = true;
      for (int j = K - 2; j >= 0; --j) {
        pcols[j] = prefix_[j] * c + static_cast<std::int64_t>(qq % static_cast<std::uint64_t>(c));
        qq /= static_cast<std::uint64_t>(c);
        ok = ok && cx_.valid[pcols[j]];
      }
      if (!ok) {
        st_.n_skip += gsize * static_cast<std::uint64_t>(c);
        continue;
      }
      for (int j = 0; j < K - 1; ++j) ptrs[j] = cx_.bits.col(static_cast<std::size_t>(pcols[j]));
      if (metric == Metric::parity) xk_.set_prefix(pcols, ptrs);
      else kern_.set_prefix(pcols, ptrs);
      const std::uint64_t rank_q0 = qp * static_cast<std::uint64_t>(c);
      for (const Item& it : group_) {
        loci[K - 1] = it.last;
        const std::uint64_t rank_base = it.base * nq + rank_q0;
        for (std::int64_t ch = 0; ch < c; ++ch) {
          const std::int64_t col = it.last * c + ch;
          if (!cx_.valid[col]) {
            ++st_.n_skip;
            continue;
          }
          pcols[K - 1] = col;
          const std::uint64_t* v = cx_.bits.col(static_cast<std::size_t>(col));
          const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
          if (metric == Metric::parity) {
            const double w = std::fabs(parity_from_xor(xk_.xor_count(v), cx_.M));
            record(st_, cx_, w, w, rank, loci, pcols);
            continue;
          }
          kern_.cells(v, cx_.colpop[col], cells);
          if (bound_) {
            const bool full = st_.top.full();
            const double thr = full ? st_.top.worst_score() : -1.0;
            const bool use_min = cx_.spec.has_min_score;
            if (full || use_min) {
              // Skip only if a bound is strictly below every acceptance threshold.
              const double cut = full ? (use_min ? std::max(thr, cx_.spec.min_score) : thr)
                                      : cx_.spec.min_score;
              double U = g2_upper_bound(cells, K) * (1.0 + 1e-6) + 1e-9 + margin_;
              if (!(U < cut)) U = g2_upper_bound_refined(cells, K) * (1.0 + 1e-6) + 1e-9 + margin_;
              if (U < cut) {
                ++st_.n_eval;
                ++st_.n_bound;
                continue;
              }
            }
          }
          const Score s = metric_score(metric, cells, K);
          record(st_, cx_, s.score, s.hist_value, rank, loci, pcols);
        }
      }
    }
  }

  const ScanContext& cx_;
  ThreadState& st_;
  PrefixKernel<K> kern_;
  XorPrefix<K> xk_;
  std::uint64_t nqp_ = 1;
  bool bound_ = false;
  double margin_ = 0.0;
  std::int64_t prefix_[K] = {};
  std::vector<Item> group_;
};

template <int K>
void run_fast(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    FastScanner<K> sc(cx, st);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) sc.anchor(a1);
  }
}

void run_simple(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) simple_anchor(cx, st, a1);
  }
}

}  // namespace

Score score_columns(const BitMatrix& bits, const std::int64_t* cols, int k, Metric metric,
                    std::int64_t* cells) {
  cell_table(bits, cols, k, cells);
  return metric_score(metric, cells, k);
}

Rescored rescore_rank(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                      const Topology& topo, Metric metric, std::uint64_t rank) {
  if (c < 1 || bits.n_cols() % static_cast<std::size_t>(c) != 0)
    throw std::invalid_argument("n_cols must be a multiple of c");
  const std::int64_t L = static_cast<std::int64_t>(bits.n_cols()) / c;
  const RankLayout lay = topo.layout(L, c);
  Rescored r;
  r.hit.rank = rank;
  r.in_bounds = topo.decode(lay, rank, r.hit.loci, r.hit.cols);
  if (!r.in_bounds) return r;
  const int k = topo.k();
  r.valid = true;
  if (col_valid)
    for (int j = 0; j < k; ++j) r.valid = r.valid && col_valid[r.hit.cols[j]];
  const Score s = score_columns(bits, r.hit.cols, k, metric, r.cells);
  r.hit.score = s.score;
  r.hist_value = s.hist_value;
  return r;
}

ScanResult scan_cpu(const BitMatrix& bits, std::int64_t c, const std::uint8_t* col_valid,
                    const Topology& topo, const ScanSpec& spec) {
  if (c < 1) throw std::invalid_argument("c must be >= 1");
  if (bits.n_cols() % static_cast<std::size_t>(c) != 0)
    throw std::invalid_argument("n_cols must be a multiple of c");
  if (spec.top_k < 0) throw std::invalid_argument("top_k must be >= 0");
  if (spec.has_min_score && std::isnan(spec.min_score))
    throw std::invalid_argument("min_score must not be NaN");
  const std::int64_t L = static_cast<std::int64_t>(bits.n_cols()) / c;
  const int k = topo.k();

  const auto t0 = std::chrono::steady_clock::now();
  const int nt = spec.n_threads > 0 ? spec.n_threads : omp_get_max_threads();

  std::vector<std::uint8_t> valid_store;
  const std::uint8_t* valid = col_valid;
  if (!valid) {
    valid_store.assign(bits.n_cols(), 1);
    valid = valid_store.data();
  }
  std::vector<std::int64_t> colpop(bits.n_cols());
  for (std::size_t j = 0; j < bits.n_cols(); ++j)
    colpop[j] = popcount_words(bits.col(j), bits.used_words());

  ScanContext cx{bits, topo, spec, topo.layout(L, c), c, k, bits.used_words(),
                 static_cast<std::int64_t>(bits.M()), valid, colpop.data()};

  std::vector<ThreadState> states;
  states.reserve(static_cast<std::size_t>(nt));
  for (int i = 0; i < nt; ++i) states.emplace_back(spec);

  if (cx.lay.total > 0) {
    if (spec.path == ScanPath::simple) {
      run_simple(cx, states, nt);
    } else {
      switch (k) {
        case 2: run_fast<2>(cx, states, nt); break;
        case 3: run_fast<3>(cx, states, nt); break;
        case 4: run_fast<4>(cx, states, nt); break;
        case 5: run_fast<5>(cx, states, nt); break;
        case 6: run_fast<6>(cx, states, nt); break;
        default: throw std::invalid_argument("k must be in [2, 6]");
      }
    }
  }

  ScanResult res;
  res.k = k;
  res.metric = spec.metric;
  res.path = spec.path == ScanPath::simple ? "simple" : "fast";
  res.n_threads = nt;
  TopK merged(spec.top_k, spec.has_min_score, spec.min_score);
  if (spec.histogram) res.histogram.assign(kHistBins, 0);
  for (const ThreadState& st : states) {
    merged.merge(st.top);
    res.n_evaluated += st.n_eval;
    res.n_skipped_invalid += st.n_skip;
    res.n_bound_skipped += st.n_bound;
    if (spec.histogram)
      for (int i = 0; i < kHistBins; ++i) res.histogram[static_cast<std::size_t>(i)] += st.hist[static_cast<std::size_t>(i)];
  }
  res.hits = merged.sorted();
  res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace hgsse
