#include "core/scan_cpu.hpp"

#include <omp.h>

#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "core/complete_case.hpp"
#include "core/counts.hpp"
#include "core/tarone.hpp"

namespace hgsse {

namespace {

struct ThreadState {
  TopK top;
  std::vector<std::int64_t> hist;
  std::uint64_t n_eval = 0;
  std::uint64_t n_skip = 0;
  std::uint64_t n_bound = 0;
  // Stratified histogram of the current anchor: [maf_bin][span_bin][kHistBins] (all
  // candidates of one first anchor share a region); flushed after every anchor.
  std::vector<std::int64_t> shist;
  std::vector<std::int64_t> sunid;      // [maf_bin][span_bin] unidentifiable counts
  bool shist_dirty = false;
  std::uint64_t n_unident = 0;
  // M12 full Tarone (only when spec.tarone_full): p_min histogram and evaluator scratch.
  std::vector<std::int64_t> thist;
  std::uint64_t t_certain = 0, t_exact = 0, t_bound = 0;
  TaroneEval tev{nullptr, 0.0};
  std::uint64_t n_pruned = 0;  // M18
  ThreadState(const ScanSpec& spec)
      : top(spec.top_k, spec.has_min_score, spec.min_score),
        hist(spec.histogram ? kHistBins : 0, 0) {
    if (spec.stratified_histogram) {
      const std::size_t ns = static_cast<std::size_t>(spec.strat_n_maf_bins) *
                             (spec.strat_span_edges.size() + 1);
      shist.assign(ns * kHistBins, 0);
      sunid.assign(ns, 0);
    }
  }
};

struct PairTable;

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
  std::int64_t* strat_global = nullptr;  // stratified histogram (shared, atomic adds)
  std::int64_t* strat_unid = nullptr;    // stratified unidentifiable counts (shared)
  std::size_t strat_per_region = 0;      // n_maf * n_span * kHistBins
  const SampleStrata* ss = nullptr;      // M6 sample strata (nullptr = off)
  std::vector<int> ss_active;            // strata counted by the scan (SampleStrata::active)
  // M7.3 complete-case counting (nullptr = off). Without sample strata cc_layout is the
  // one-range layout (words [0, used_words), size M, minimum min_complete) and ss_active
  // lists its single range when it is active.
  const BitMatrix* pres = nullptr;
  SampleStrata cc_layout;
  // M18 pruning (prune = false: nothing below is read). Slots are the counted strata
  // (ss_active order; one slot without sample strata); a live mask has bit s set while slot
  // s can still be informative. dead(): no live slot, or (contrast) fewer than two groups
  // with a live slot.
  bool prune = false;
  std::vector<std::int32_t> nvalid;      // valid channels per locus
  std::size_t bin0 = 0;                  // hist_bin(0.0)
  std::uint64_t all_slots = 1;
  bool contrast = false;
  std::vector<std::int32_t> slot_group;  // compact group index per slot (contrast)
  const PairTable* pairs = nullptr;      // pair rule (nullptr: off)
  bool prune_gate = true;                // cost gate on (HGSSE_PRUNE_GATE=0: always prune)
  std::vector<std::int32_t> vch;         // valid channels of locus l: vch[vch_off[l] ..
  std::vector<std::int32_t> vch_off;     //   vch_off[l + 1]), ascending

  bool dead(std::uint64_t live) const noexcept {
    if (!contrast) return live == 0;
    std::uint64_t gm = 0;
    while (live) {
      const int s = std::countr_zero(live);
      live &= live - 1;
      gm |= std::uint64_t{1} << slot_group[static_cast<std::size_t>(s)];
      if (gm & (gm - 1)) return false;
    }
    return true;
  }
};

// M18 pair rule: for column pairs (a, b) at a locus distance d covered by the topology's
// within-block offsets, the mask of slots in which their 2x2 table (complete-case: over the
// samples present at both loci) has an empty cell or a total below the slot's minimum. Every
// table of k >= 3 sites containing such a pair has, in that slot, an empty +1 and an empty
// -1 cell (the empty pair cell splits into 2^(k-2) >= 2 cells of both signs) or too small a
// total, so the slot is not informative. Pairs not covered return 0 (no claim).
struct PairTable {
  std::int64_t c = 1, Dmax = -1, n_off = 0;
  std::vector<std::int32_t> off_idx;  // [0, Dmax] -> offset index or -1
  bool wide = false;                  // 64-bit masks (more than 8 slots)
  std::vector<std::uint8_t> m8;
  std::vector<std::uint64_t> m64;
  std::size_t entry(std::int64_t a, std::int32_t oi, std::int64_t b, std::int64_t lb) const noexcept {
    return (static_cast<std::size_t>(a) * static_cast<std::size_t>(n_off) +
            static_cast<std::size_t>(oi)) * static_cast<std::size_t>(c) +
           static_cast<std::size_t>(b - lb * c);
  }
  std::uint64_t get(std::int64_t a, std::int64_t la, std::int64_t b, std::int64_t lb) const noexcept {
    const std::int64_t d = lb - la;
    if (d > Dmax) return 0;
    const std::int32_t oi = off_idx[static_cast<std::size_t>(d)];
    if (oi < 0) return 0;
    const std::size_t e = entry(a, oi, b, lb);
    return wide ? m64[e] : m8[e];
  }
};

// Stratum (maf_bin, span_bin) offset into ThreadState::shist.
inline std::size_t strat_offset(const ScanContext& cx, const std::int64_t* loci,
                                const std::int64_t* cols) {
  const ScanSpec& sp = cx.spec;
  std::uint8_t mb = sp.strat_col_maf_bin[cols[0]];
  for (int j = 1; j < cx.k; ++j) mb = std::min(mb, sp.strat_col_maf_bin[cols[j]]);
  const std::int64_t span = loci[cx.k - 1] - loci[0];
  std::size_t sb = 0;
  while (sb < sp.strat_span_edges.size() && sp.strat_span_edges[sb] <= span) ++sb;
  return (static_cast<std::size_t>(mb) * (sp.strat_span_edges.size() + 1) + sb) *
         static_cast<std::size_t>(kHistBins);
}

// Add the current anchor's stratified counts into the shared array (region of a1) and
// clear them. Integer atomic adds: the total is independent of thread interleaving.
inline void flush_strat(const ScanContext& cx, ThreadState& st, std::int64_t a1) {
  if (!cx.spec.stratified_histogram || !st.shist_dirty) return;
  const std::size_t region = static_cast<std::size_t>(a1 / cx.spec.strat_region_size);
  std::int64_t* g = cx.strat_global + region * cx.strat_per_region;
  for (std::size_t i = 0; i < st.shist.size(); ++i) {
    if (st.shist[i] != 0) {
      std::atomic_ref<std::int64_t>(g[i]).fetch_add(st.shist[i], std::memory_order_relaxed);
      st.shist[i] = 0;
    }
  }
  std::int64_t* u = cx.strat_unid + region * st.sunid.size();
  for (std::size_t i = 0; i < st.sunid.size(); ++i) {
    if (st.sunid[i] != 0) {
      std::atomic_ref<std::int64_t>(u[i]).fetch_add(st.sunid[i], std::memory_order_relaxed);
      st.sunid[i] = 0;
    }
  }
  st.shist_dirty = false;
}

// M12: add one testable candidate's p_min (lower bound) to the thread's Tarone histogram.
inline void tarone_add(ThreadState& st, const TaroneValue& v) {
  ++st.thist[static_cast<std::size_t>(tarone_bin(v.log10_p))];
  if (v.kind == TaroneKind::certain) ++st.t_certain;
  else if (v.kind == TaroneKind::exact) ++st.t_exact;
  else ++st.t_bound;
}
inline void tarone_plain(ThreadState& st, const std::int64_t* cells, int k) {
  tarone_add(st, st.tev.table(cells, k));
}
inline void tarone_strata(ThreadState& st, const std::int64_t* cells, int n_strata, int k,
                          std::int64_t min_size) {
  tarone_add(st, st.tev.strata(cells, n_strata, k, min_size));
}

// Both a +cell and a -cell empty (the g2 convention for an empty feasible interval).
inline bool unidentifiable_table(const std::int64_t* cells, int k) noexcept {
  bool zp = false, zm = false;
  for (int x = 0; x < (1 << k); ++x)
    if (cells[x] == 0) {
      if (((k - __builtin_popcount(static_cast<unsigned>(x))) & 1) == 0) zp = true;
      else zm = true;
    }
  return zp && zm;
}

inline void record(ThreadState& st, const ScanContext& cx, double score, double hv,
                   std::uint64_t rank, const std::int64_t* loci, const std::int64_t* cols,
                   const std::int64_t* cells = nullptr) {
  ++st.n_eval;
  if (cx.spec.histogram) ++st.hist[static_cast<std::size_t>(hist_bin(hv))];
  // Every g2 scan counts unidentifiable tables (M7.1; before, only with a histogram).
  const bool unid = cells && score == 0.0 && cx.spec.metric == Metric::g2 &&
                    unidentifiable_table(cells, cx.k);
  if (unid) ++st.n_unident;
  if (cx.spec.stratified_histogram) {
    const std::size_t off = strat_offset(cx, loci, cols);
    ++st.shist[off + static_cast<std::size_t>(hist_bin(hv))];
    if (unid) ++st.sunid[off / static_cast<std::size_t>(kHistBins)];
    st.shist_dirty = true;
  }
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

// M18: one pruned candidate, recorded exactly as record() / record_strat() record an
// untestable candidate (score 0, histogram value 0, unidentifiable).
inline void record_unid(ThreadState& st, const ScanContext& cx, std::uint64_t rank,
                        const std::int64_t* loci, const std::int64_t* cols) {
  ++st.n_eval;
  ++st.n_unident;
  ++st.n_pruned;
  if (cx.spec.histogram) ++st.hist[cx.bin0];
  if (cx.spec.stratified_histogram) {
    const std::size_t off = strat_offset(cx, loci, cols);
    ++st.shist[off + cx.bin0];
    ++st.sunid[off / static_cast<std::size_t>(kHistBins)];
    st.shist_dirty = true;
  }
  if (st.top.accepts(0.0, rank)) {
    Hit h;
    h.rank = rank;
    h.score = 0.0;
    for (int j = 0; j < cx.k; ++j) {
      h.loci[j] = loci[j];
      h.cols[j] = cols[j];
    }
    st.top.push(h);
  }
}

// M18: the valid prefix channel combos of one placement group (first K-1 loci fixed; items
// = last loci) are walked as an odometer over each prefix site's valid channels (site 0
// most significant, so in ascending prefix combo qp as the unpruned loop; no divisions).
// Combos with an invalid prefix column are counted in n_skip in bulk, as the unpruned loop
// counts them (all c last channels of every item). visit(qp) handles the combo whose
// columns are in pcols[0..K-2] (changed sites from j0 on) and returns -1, or the first dead
// depth d: then the rest of the combos sharing digits 0..d -- the current one and those
// after it -- are untestable; prune_block records them and the walk continues after them.
// M18: per-scanner (per-thread) choice between the pruned and the unpruned flush of a
// placement group, by measured cost (both record identically, so only n_pruned -- and with
// several threads its dependence on the scheduling -- is affected). Phases, sized in
// enumerated candidates (valid or not): the pruned flush runs until kSample candidates;
// if it skipped >= 1/5 of them it is kept for the next kRun candidates; otherwise the
// unpruned flush runs until kSample candidates and the one with the lower time per
// candidate is used for the next kRun. Then it samples again. (On dense data the checks
// save little and the pruned loop's speed relative to the unpruned one varied from -15 %
// to +8 % between datasets, so no fixed rule fits; groups can be ~1 us of work, too short
// to time one by one.)
class PruneGate {
 public:
  static constexpr std::uint64_t kSample = 1u << 15, kRun = 16 * kSample;
  bool pruned() const noexcept { return phase_ == 0 || (phase_ == 2 && run_pruned_); }
  bool sampling() const noexcept { return phase_ != 2; }
  void done(std::uint64_t n_enum, std::uint64_t n_pruned, std::int64_t ticks) noexcept {
    n_ += n_enum;
    if (phase_ == 0) {
      pa_ += n_pruned;
      ta_ += ticks;
      if (n_ < kSample) return;
      na_ = n_;
      n_ = 0;
      if (pa_ * 5 >= na_) start_run(true);
      else phase_ = 1;
    } else if (phase_ == 1) {
      tb_ += ticks;
      if (n_ < kSample) return;
      // time per candidate: ta / na versus tb / nb (cross-multiplied in doubles)
      start_run(static_cast<double>(ta_) * static_cast<double>(n_) <=
                static_cast<double>(tb_) * static_cast<double>(na_));
      n_ = 0;
    } else if (n_ >= kRun) {
      phase_ = 0;
      n_ = pa_ = 0;
      ta_ = tb_ = 0;
    }
  }
  static std::int64_t clock() noexcept {
    return std::chrono::steady_clock::now().time_since_epoch().count();
  }

 private:
  void start_run(bool p) noexcept {
    run_pruned_ = p;
    phase_ = 2;
  }
  int phase_ = 0;  // 0: sample pruned, 1: sample unpruned, 2: run
  bool run_pruned_ = true;
  std::uint64_t n_ = 0, na_ = 0, pa_ = 0;
  std::int64_t ta_ = 0, tb_ = 0;
};

struct PrefixDigits {
  const std::int32_t* lst[kMaxK];  // valid channels of prefix site j
  int nv[kMaxK];                   // their number
  int idx[kMaxK];                  // current position in lst[j]
  std::uint64_t qd[kMaxK];         // channel_j * c^(K-2-j): digit j's part of qp
};

// Candidates of the rest of the d-block from the current digits on (see walk_prefixes):
// recorded as the unpruned loop would record untestable candidates; in bulk when nothing
// about them is per-candidate (no stratified histogram and a top-K that rejects score 0
// whatever the rank), else one by one in rank order.
template <int K, class Items>
void prune_block(const ScanContext& cx, ThreadState& st, const Items& group,
                 const std::int64_t* prefix, std::int64_t* pcols, PrefixDigits dg, int d,
                 std::uint64_t vlast, const std::uint64_t* powc) {
  constexpr int P = K - 1;
  const std::int64_t c = cx.c;
  const std::uint64_t uc = static_cast<std::uint64_t>(c);
  std::uint64_t tot = 1, pos = 0;
  for (int j = d + 1; j < P; ++j) {
    pos = pos * static_cast<std::uint64_t>(dg.nv[j]) + static_cast<std::uint64_t>(dg.idx[j]);
    tot *= static_cast<std::uint64_t>(dg.nv[j]);
  }
  const std::uint64_t n = tot - pos;  // combos left in the block
  const std::uint64_t gc = static_cast<std::uint64_t>(group.size()) * uc;
  if (!cx.spec.stratified_histogram && st.top.rejects_all(0.0)) {
    st.n_eval += n * vlast;
    st.n_unident += n * vlast;
    st.n_pruned += n * vlast;
    st.n_skip += n * (gc - vlast);
    if (cx.spec.histogram) st.hist[cx.bin0] += static_cast<std::int64_t>(n * vlast);
    return;
  }
  const std::uint64_t nq = cx.lay.nq;
  std::int64_t loci[K];
  for (int j = 0; j < P; ++j) loci[j] = prefix[j];
  for (;;) {
    std::uint64_t qp = 0;
    for (int j = 0; j < P; ++j) qp += dg.qd[j];
    const std::uint64_t rank_q0 = qp * uc;
    for (const auto& it : group) {
      loci[K - 1] = it.last;
      const std::uint64_t rank_base = it.base * nq + rank_q0;
      for (std::int64_t ch = 0; ch < c; ++ch) {
        const std::int64_t col = it.last * c + ch;
        if (!cx.valid[col]) {
          ++st.n_skip;
          continue;
        }
        pcols[K - 1] = col;
        record_unid(st, cx, rank_base + static_cast<std::uint64_t>(ch), loci, pcols);
      }
    }
    int j = P - 1;
    while (j > d && ++dg.idx[j] == dg.nv[j]) {
      dg.idx[j] = 0;
      --j;
    }
    if (j <= d) return;
    for (int i = j; i < P; ++i) {
      const std::int64_t ch = dg.lst[i][dg.idx[i]];
      pcols[i] = prefix[i] * c + ch;
      dg.qd[i] = static_cast<std::uint64_t>(ch) * powc[P - 1 - i];
    }
  }
}

template <int K, class Items, class Visit>
inline void walk_prefixes(const ScanContext& cx, ThreadState& st, const Items& group,
                          const std::int64_t* prefix, std::uint64_t nqp,
                          const std::uint64_t* powc, std::int64_t* pcols, Visit&& visit) {
  constexpr int P = K - 1;
  const std::int64_t c = cx.c;
  const std::uint64_t gc = static_cast<std::uint64_t>(group.size()) * static_cast<std::uint64_t>(c);
  PrefixDigits dg;
  std::uint64_t prod = 1;
  for (int j = 0; j < P; ++j) {
    const std::size_t l = static_cast<std::size_t>(prefix[j]);
    dg.lst[j] = cx.vch.data() + cx.vch_off[l];
    dg.nv[j] = cx.vch_off[l + 1] - cx.vch_off[l];
    dg.idx[j] = 0;
    prod *= static_cast<std::uint64_t>(dg.nv[j]);
  }
  st.n_skip += (nqp - prod) * gc;
  if (prod == 0) return;
  std::uint64_t vlast = 0;
  for (const auto& it : group) vlast += static_cast<std::uint64_t>(cx.nvalid[it.last]);
  int j0 = 0;
  for (;;) {
    for (int j = j0; j < P; ++j) {
      const std::int64_t ch = dg.lst[j][dg.idx[j]];
      pcols[j] = prefix[j] * c + ch;
      dg.qd[j] = static_cast<std::uint64_t>(ch) * powc[P - 1 - j];
    }
    std::uint64_t qp = 0;
    for (int j = 0; j < P; ++j) qp += dg.qd[j];
    const int d = visit(qp);
    int j = P - 1;
    if (d >= 0) {
      prune_block<K>(cx, st, group, prefix, pcols, dg, d, vlast, powc);
      for (int i = d + 1; i < P; ++i) dg.idx[i] = 0;
      j = d;
    }
    while (j >= 0 && ++dg.idx[j] == dg.nv[j]) {
      dg.idx[j] = 0;
      --j;
    }
    if (j < 0) return;
    j0 = j;
  }
}

// Slot mask of pairs (pcols[i], col at locus lb) for i < n that the pair rule marks.
inline std::uint64_t pair_mask(const PairTable& pt, const std::int64_t* pcols,
                               const std::int64_t* loci, int n, std::int64_t col,
                               std::int64_t lb) noexcept {
  std::uint64_t m = 0;
  for (int i = 0; i < n; ++i) m |= pt.get(pcols[i], loci[i], col, lb);
  return m;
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
      if (cx.spec.tarone_full && !unidentifiable_table(cells, k)) tarone_plain(st, cells, k);
      record(st, cx, s.score, s.hist_value, base + q, loci, cols, cells);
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
    bound_ = cx.spec.metric == Metric::g2 && cx.spec.g2_bound_skip && !cx.spec.histogram &&
             !cx.spec.stratified_histogram;
    tarone_ = cx.spec.tarone_full;
    // Absolute rounding of the computed g2 is ~ M * eps; keep a generous margin.
    margin_ = 1e-11 * static_cast<double>(cx.M);
    prune_ = cx.prune && cx.spec.metric == Metric::g2;
    powc_[0] = 1;
    for (int j = 1; j < K; ++j) powc_[j] = powc_[j - 1] * static_cast<std::uint64_t>(cx.c);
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

  // M18: flush with pruning (g2 only). Same candidates, same order, same records as flush()
  // except that candidates proven untestable are recorded by record_unid / prune_block
  // without counting their tables.
  void flush_pruned() {
    const PairTable* pt = cx_.pairs;
    std::int64_t pcols[K], loci[K];
    const std::uint64_t* ptrs[K];
    for (int j = 0; j < K - 1; ++j) loci[j] = prefix_[j];
    // The visitor is kept out of line: inlined into the walker, the item loop ran 10-15 %
    // slower than the unpruned loop on dense data (code generation; measured with cycle
    // counters, M18), out of line it runs as fast or faster.
    walk_prefixes<K>(cx_, st_, group_, prefix_, nqp_, powc_, pcols,
                     [&](std::uint64_t qp) __attribute__((noinline)) {
      for (int j = 0; j < K - 1; ++j) ptrs[j] = cx_.bits.col(static_cast<std::size_t>(pcols[j]));
      const int d = kern_.set_prefix_checked(pcols, ptrs, [&](int j) {
        return pt != nullptr && pair_mask(*pt, pcols, loci, j, pcols[j], loci[j]) != 0;
      });
      if (d >= 0) return d;
      if (pt != nullptr) items_g2<true>(pcols, loci, qp, pt);
      else items_g2<false>(pcols, loci, qp, nullptr);
      return -1;
    });
  }

  // The g2 inner loop over the group's items x last channels for prefix combo qp (prefix
  // columns already in pcols[0..K-2] and in kern_). Shared by flush() and flush_pruned() so
  // that both compile to the same loop; kPair adds the M18 per-candidate pair check.
  template <bool kPair>
  [[gnu::always_inline]] inline void items_g2(std::int64_t* pcols, std::int64_t* loci,
                                              std::uint64_t qp, const PairTable* pt) {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    std::int64_t cells[1 << K];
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
        const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
        if constexpr (kPair) {
          if (pair_mask(*pt, pcols, loci, K - 1, col, it.last) != 0) {
            record_unid(st_, cx_, rank, loci, pcols);
            continue;
          }
        }
        kern_.cells(cx_.bits.col(static_cast<std::size_t>(col)), cx_.colpop[col], cells);
        if (tarone_ && !unidentifiable_table(cells, K)) tarone_plain(st_, cells, K);  // M12
        if (bound_ && unidentifiable_table(cells, K)) {
          // g2 = z = 0 by convention (exactly what metric_score returns): record it before
          // any bound so that n_unidentifiable is exact under bound skipping.
          record(st_, cx_, 0.0, 0.0, rank, loci, pcols, cells);
          continue;
        }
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
        const Score s = metric_score(Metric::g2, cells, K);
        record(st_, cx_, s.score, s.hist_value, rank, loci, pcols, cells);
      }
    }
  }

  void flush() {
    if (prune_) {
      flush_gated();
      return;
    }
    flush_plain();
  }

  // M18: the pruned or the unpruned flush, as gate_ chooses.
  [[gnu::noinline]] void flush_gated() {
    const bool use = !cx_.prune_gate || gate_.pruned();
    if (use != last_pruned_) {
      kern_.invalidate();
      last_pruned_ = use;
    }
    const std::uint64_t n0 = st_.n_eval + st_.n_skip, p0 = st_.n_pruned;
    if (!gate_.sampling()) {  // run phase: no clock reads
      if (use) flush_pruned();
      else flush_plain();
      gate_.done(st_.n_eval + st_.n_skip - n0, 0, 0);
      return;
    }
    const std::int64_t t0 = PruneGate::clock();
    if (use) flush_pruned();
    else flush_plain();
    gate_.done(st_.n_eval + st_.n_skip - n0, st_.n_pruned - p0, PruneGate::clock() - t0);
  }

  // The unpruned flush (the pre-M18 flush body, unchanged).
  [[gnu::always_inline]] inline void flush_plain() {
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
          if (tarone_ && !unidentifiable_table(cells, K)) tarone_plain(st_, cells, K);  // M12
          if (bound_ && unidentifiable_table(cells, K)) {
            // g2 = z = 0 by convention (exactly what metric_score returns): record it before
            // any bound so that n_unidentifiable is exact under bound skipping.
            record(st_, cx_, 0.0, 0.0, rank, loci, pcols, cells);
            continue;
          }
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
          record(st_, cx_, s.score, s.hist_value, rank, loci, pcols, cells);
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
  bool tarone_ = false;
  bool prune_ = false;
  PruneGate gate_;
  bool last_pruned_ = true;
  double margin_ = 0.0;
  std::uint64_t powc_[K] = {};
  std::int64_t prefix_[K] = {};
  std::vector<Item> group_;
};

// ===========================================================================
// M6 sample-side strata (spec §15). Separate code path: the unstratified scanners above are
// not touched. Both paths below compute identical per-stratum integer tables and score them
// with the same function (strata_score(StratSolver::solve(...))), so results are identical
// across paths and thread counts.
// ===========================================================================
inline void record_strat(ThreadState& st, const ScanContext& cx, double score, double hv,
                         bool unid, std::uint64_t rank, const std::int64_t* loci,
                         const std::int64_t* cols) {
  ++st.n_eval;
  if (cx.spec.histogram) ++st.hist[static_cast<std::size_t>(hist_bin(hv))];
  if (unid) ++st.n_unident;
  if (cx.spec.stratified_histogram) {
    const std::size_t off = strat_offset(cx, loci, cols);
    ++st.shist[off + static_cast<std::size_t>(hist_bin(hv))];
    if (unid) ++st.sunid[off / static_cast<std::size_t>(kHistBins)];
    st.shist_dirty = true;
  }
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

// M9 group contrast: score one candidate whose per-cell tables are in `cells` (layout order,
// inactive rows zero), with bound skipping when `bound` (no histogram). Shared by the fast
// scanners (plain and complete-case); the simple paths call ContrastSolver::solve directly.
// Untestable candidates (fewer than two informative groups) score 0 and count as
// unidentifiable before any bound is tried, so the counters do not depend on skipping.
inline bool contrast_need_z(const ScanSpec& sp) { return sp.histogram || sp.stratified_histogram; }

void contrast_candidate(const ScanContext& cx, ThreadState& st, const std::int64_t* cells,
                        int K, ContrastSolver& solver, bool bound, double margin,
                        std::uint64_t rank, const std::int64_t* loci, const std::int64_t* cols) {
  const SampleStrata& ss = *cx.ss;
  if (ContrastSolver::n_groups_informative(cells, ss, K) < 2) {
    record_strat(st, cx, 0.0, 0.0, true, rank, loci, cols);
    return;
  }
  const bool need_z = contrast_need_z(cx.spec);
  const bool full = st.top.full();
  const bool use_min = cx.spec.has_min_score;
  if (bound && (full || use_min)) {
    // g2_contrast <= g2_het(all cells) <= g2_sum <= sum of the per-cell bounds.
    const double cut = full ? (use_min ? std::max(st.top.worst_score(), cx.spec.min_score)
                                       : st.top.worst_score())
                            : cx.spec.min_score;
    double U = g2_stratified_upper_bound(cells, ss.n_strata(), K, ss.min_stratum_size, false) *
                   (1.0 + 1e-6) + 1e-9 + margin;
    if (!(U < cut))
      U = g2_stratified_upper_bound(cells, ss.n_strata(), K, ss.min_stratum_size, true) *
              (1.0 + 1e-6) + 1e-9 + margin;
    if (U < cut) {
      ++st.n_eval;
      ++st.n_bound;
      return;
    }
    solver.prepare(cells, ss, K);
    if (solver.g2_sum() * (1.0 + 1e-6) + 1e-9 + margin < cut) {
      ++st.n_eval;
      ++st.n_bound;
      return;
    }
    const StratScore s = contrast_score(solver.finish(nullptr, need_z));
    record_strat(st, cx, s.score, s.hist_value, false, rank, loci, cols);
    return;
  }
  const StratScore s = contrast_score(solver.solve(cells, ss, K, nullptr, need_z));
  record_strat(st, cx, s.score, s.hist_value, false, rank, loci, cols);
}

void simple_anchor_strata(const ScanContext& cx, ThreadState& st, std::int64_t a1,
                          std::vector<std::int64_t>& cells, StratSolver& solver,
                          ContrastSolver& csolver) {
  const std::uint64_t nq = cx.lay.nq;
  const std::uint64_t lo = static_cast<std::uint64_t>(a1) * cx.lay.per_anchor;
  const std::uint64_t hi = lo + cx.lay.per_anchor;
  const int k = cx.k;
  const std::uint64_t c = static_cast<std::uint64_t>(cx.c);
  std::int64_t loci[kMaxK], cols[kMaxK];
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
      if (cx.spec.strata_score == StrataScore::contrast) {
        const StratScore s = score_columns_contrast(cx.bits, *cx.ss, cols, k, cells.data(),
                                                    csolver, contrast_need_z(cx.spec));
        record_strat(st, cx, s.score, s.hist_value, s.n_informative < 2, base + q, loci, cols);
        continue;
      }
      const StratScore s = score_columns_strata(cx.bits, *cx.ss, cols, k, cx.spec.strata_score,
                                                cells.data(), solver);
      if (cx.spec.tarone_full && s.n_informative > 0)  // M12
        tarone_strata(st, cells.data(), cx.ss->n_strata(), k, cx.ss->min_stratum_size);
      record_strat(st, cx, s.score, s.hist_value, s.n_informative == 0, base + q, loci, cols);
    }
  }
}

// Prefix kernel over the stratum-sorted matrix: the same word-major AND-monomial buffer as
// PrefixKernel, filled only over the active strata's word ranges; prefix popcounts and the
// per-candidate reductions are done per stratum range.
template <int K>
class StratPrefixKernel {
 public:
  static constexpr int H = 1 << (K - 1);
  static constexpr std::size_t kSlack = 8;

  StratPrefixKernel(const SampleStrata& st, const std::vector<int>& active)
      : st_(st), active_(active) {
    std::size_t nw = 0;
    for (int h : active_)
      nw = std::max(nw, static_cast<std::size_t>(st.word_off[h] + st.n_words[h]));
    buf_.assign((nw + kSlack) * H, 0);
    np_.assign(static_cast<std::size_t>(st.n_strata()) * H, 0);
    for (int h : active_) {
      for (std::int64_t w = st.word_off[h]; w < st.word_off[h] + st.n_words[h]; ++w)
        buf_[static_cast<std::size_t>(w) * H] = ~std::uint64_t{0};
      np_[static_cast<std::size_t>(h) * H] = st.size[h];
    }
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
  }

  void set_prefix(const std::int64_t* col_ids, const std::uint64_t* const* col_ptrs) {
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    if (j0 == K - 1) return;
    for (int j = j0; j < K - 1; ++j) cur_[j] = col_ids[j];
    std::uint64_t* __restrict buf = buf_.data();
    const int from = 1 << j0;
    for (int h : active_) {
      const std::size_t w0 = static_cast<std::size_t>(st_.word_off[h]);
      const std::size_t w1 = w0 + static_cast<std::size_t>(st_.n_words[h]);
      for (std::size_t w = w0; w < w1; ++w) {
        std::uint64_t* row = buf + w * H;
        for (int j = j0; j < K - 1; ++j) {
          const std::uint64_t vw = col_ptrs[j][w];
          const int lo = 1 << j;
          for (int T = 0; T < lo; ++T) row[T | lo] = row[T] & vw;
        }
      }
      std::uint64_t acc[H] = {};
      for (std::size_t w = w0; w < w1; ++w) {
        const std::uint64_t* row = buf + w * H;
        for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T]));
      }
      std::int64_t* np = &np_[static_cast<std::size_t>(h) * H];
      for (int T = from; T < H; ++T) np[T] = static_cast<std::int64_t>(acc[T]);
    }
  }

  // M18 pruning variant of set_prefix (PrefixKernel::set_prefix_checked per stratum). Slot s
  // is active_[s]; live_[j] = slots whose tables of sites 0..j have no empty cell and that
  // no pair among sites 0..j marks. Every active stratum is always built (the scoring reads
  // all of them). Returns the first depth d with cx.dead(live) or -1.
  template <class PairMaskFn>
  int set_prefix_checked(const std::int64_t* col_ids, const std::uint64_t* const* col_ptrs,
                         const ScanContext& cx, PairMaskFn&& pair_mask_fn) {
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    if (dead_ >= 0) {
      if (j0 > dead_) return dead_;
      dead_ = -1;
    }
    std::uint64_t* __restrict buf = buf_.data();
    for (int j = j0; j < K - 1; ++j) {
      cur_[j] = col_ids[j];
      std::uint64_t live = j == 0 ? cx.all_slots : live_[j - 1];
      if (j > 0) {
        live &= ~pair_mask_fn(j);
        if (cx.dead(live)) return mark_dead(j);
      }
      const int lo = 1 << j;
      const int S = lo << 1;
      for (std::size_t s = 0; s < active_.size(); ++s) {
        const int h = active_[s];
        const std::size_t w0 = static_cast<std::size_t>(st_.word_off[h]);
        const std::size_t w1 = w0 + static_cast<std::size_t>(st_.n_words[h]);
        const std::uint64_t* __restrict v = col_ptrs[j];
        std::uint64_t acc[H] = {};
        for (std::size_t w = w0; w < w1; ++w) {
          std::uint64_t* row = buf + w * H;
          const std::uint64_t vw = v[w];
          for (int T = 0; T < lo; ++T) {
            const std::uint64_t r = row[T] & vw;
            row[T | lo] = r;
            acc[T] += static_cast<std::uint64_t>(std::popcount(r));
          }
        }
        std::int64_t* np = &np_[static_cast<std::size_t>(h) * H];
        for (int T = 0; T < lo; ++T) np[T | lo] = static_cast<std::int64_t>(acc[T]);
        const std::uint64_t bit = std::uint64_t{1} << s;
        if (!(live & bit)) continue;
        std::int64_t t[H < 2 ? 2 : H];
        for (int T = 0; T < S; ++T) t[T] = np[T];
        for (int b = 0; b <= j; ++b) {
          const int bb = 1 << b;
          for (int T = 0; T < S; ++T)
            if (!(T & bb)) t[T] -= t[T | bb];
        }
        bool empty = false;
        for (int T = 0; T < S; ++T) empty = empty || t[T] == 0;
        if (empty) live &= ~bit;
      }
      live_[j] = live;
      if (cx.dead(live)) return mark_dead(j);
    }
    return -1;
  }
  // Live slots of the whole prefix (valid after set_prefix_checked returned -1).
  std::uint64_t live() const noexcept { return live_[K - 2]; }

  // acc[T] = popcount(AND_{j in T} prefix_j & v) over words [w0, w1), T < H.
  void range_counts(const std::uint64_t* __restrict v, std::size_t w0, std::size_t w1,
                    std::uint64_t* acc) const {
    const std::uint64_t* __restrict buf = buf_.data();
#if HGSSE_AVX512_POPCNT
    if constexpr (H >= 8) {
      constexpr int R = H / 8;
      __m512i a[R];
      for (int r = 0; r < R; ++r) a[r] = _mm512_setzero_si512();
      for (std::size_t w = w0; w < w1; ++w) {
        const __m512i vw = _mm512_set1_epi64(static_cast<long long>(v[w]));
        const std::uint64_t* row = buf + w * H;
        for (int r = 0; r < R; ++r)
          a[r] = _mm512_add_epi64(a[r], _mm512_popcnt_epi64(_mm512_and_si512(
                                            _mm512_loadu_si512(row + 8 * r), vw)));
      }
      for (int r = 0; r < R; ++r) _mm512_storeu_si512(acc + 8 * r, a[r]);
    } else {
      constexpr int G = 8 / H;
      alignas(64) long long idx_arr[8];
      for (int l = 0; l < 8; ++l) idx_arr[l] = l / H;
      const __m512i idx = _mm512_load_si512(idx_arr);
      __m512i a = _mm512_setzero_si512();
      for (std::size_t w = w0; w < w1; w += G) {
        const std::size_t rem = w1 - w;
        const unsigned mk = rem >= static_cast<std::size_t>(G) ? (1u << G) - 1
                                                                : (1u << rem) - 1;
        const __m512i vv = _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mk), v + w);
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
    for (std::size_t w = w0; w < w1; ++w) {
      const std::uint64_t vw = v[w];
      const std::uint64_t* row = buf + w * H;
      for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T] & vw));
    }
#endif
  }

  // Per-stratum cell tables (rows of 2^K) of the active strata; other rows untouched.
  void cells(const std::uint64_t* v, std::int64_t* out) const {
    alignas(64) std::uint64_t acc[H < 8 ? 8 : H];
    for (int h : active_) {
      const std::size_t w0 = static_cast<std::size_t>(st_.word_off[h]);
      range_counts(v, w0, w0 + static_cast<std::size_t>(st_.n_words[h]), acc);
      std::int64_t* n = out + (static_cast<std::size_t>(h) << K);
      const std::int64_t* np = &np_[static_cast<std::size_t>(h) * H];
      for (int T = 0; T < H; ++T) {
        n[T] = np[T];
        n[H | T] = static_cast<std::int64_t>(acc[T]);  // T = 0: popcount of v in stratum h
      }
      mobius_superset_k<K>(n);
    }
  }

 public:
  // M18: see PrefixKernel::invalidate.
  void invalidate() noexcept {
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
    dead_ = -1;
  }

 private:
  int mark_dead(int j) {
    dead_ = j;
    for (int i = j + 1; i < K - 1; ++i) cur_[i] = -1;
    return j;
  }

  const SampleStrata& st_;
  const std::vector<int>& active_;
  std::vector<std::uint64_t> buf_;
  std::vector<std::int64_t> np_;
  std::int64_t cur_[K > 1 ? K - 1 : 1];
  int dead_ = -1;
  std::uint64_t live_[K > 1 ? K - 1 : 1] = {};
};

template <int K>
class StratFastScanner {
 public:
  StratFastScanner(const ScanContext& cx, ThreadState& st)
      : cx_(cx), st_(st), kern_(*cx.ss, cx.ss_active),
        cells_(static_cast<std::size_t>(cx.ss->n_strata()) << K, 0) {
    nqp_ = 1;
    for (int j = 0; j < K - 1; ++j) nqp_ *= static_cast<std::uint64_t>(cx.c);
    bound_ = cx.spec.g2_bound_skip && !cx.spec.histogram && !cx.spec.stratified_histogram;
    tarone_ = cx.spec.tarone_full;
    margin_ = 1e-11 * static_cast<double>(cx.M);
    prune_ = cx.prune;
    powc_[0] = 1;
    for (int j = 1; j < K; ++j) powc_[j] = powc_[j - 1] * static_cast<std::uint64_t>(cx.c);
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

  // Bound on the score for skipping (score units). n_inf >= 1.
  double score_bound(bool refined, int n_inf) const {
    const SampleStrata& ss = *cx_.ss;
    const double U = g2_stratified_upper_bound(cells_.data(), ss.n_strata(), K,
                                               ss.min_stratum_size, refined) *
                         (1.0 + 1e-6) + 1e-9 + margin_;
    if (cx_.spec.strata_score == StrataScore::common) return U;
    if (!(U < std::numeric_limits<double>::infinity())) return U;
    const double lp = chi2_log10_sf(U, n_inf);
    return (lp < 0.0 ? -lp : 0.0) * (1.0 + 1e-9) + 1e-9;
  }

  // Score one candidate whose per-stratum tables are in cells_ (the inner loop of flush()).
  void score_cells(std::uint64_t rank, const std::int64_t* loci, const std::int64_t* pcols) {
    const SampleStrata& ss = *cx_.ss;
    const int S = ss.n_strata();
    if (cx_.spec.strata_score == StrataScore::contrast) {  // M9
      contrast_candidate(cx_, st_, cells_.data(), K, csolver_, bound_, margin_, rank, loci,
                         pcols);
      return;
    }
    const int n_inf = StratSolver::n_informative(cells_.data(), S, K, ss.min_stratum_size);
    if (n_inf == 0) {
      record_strat(st_, cx_, 0.0, 0.0, true, rank, loci, pcols);
      return;
    }
    if (tarone_) tarone_strata(st_, cells_.data(), S, K, ss.min_stratum_size);  // M12
    if (bound_) {
      // No histogram: only the score matters. Stage 1: cheap bounds on g2_sum; stage 2
      // (after the per-stratum null fits): common -> concavity bound on g2_common;
      // sum -> the score itself (it needs only g2_sum and n_informative).
      const bool full = st_.top.full();
      const bool use_min = cx_.spec.has_min_score;
      const double cut = !(full || use_min) ? -std::numeric_limits<double>::infinity()
                         : full ? (use_min ? std::max(st_.top.worst_score(), cx_.spec.min_score)
                                           : st_.top.worst_score())
                                : cx_.spec.min_score;
      if (full || use_min) {
        double U = score_bound(false, n_inf);
        if (!(U < cut)) U = score_bound(true, n_inf);
        if (U < cut) {
          ++st_.n_eval;
          ++st_.n_bound;
          return;
        }
      }
      solver_.prepare(cells_.data(), S, K, ss.min_stratum_size);
      if (cx_.spec.strata_score == StrataScore::sum_p) {
        StratG2Result r;
        r.g2_sum = solver_.g2_sum();
        r.n_informative = n_inf;
        const StratScore s = strata_score(r, StrataScore::sum_p);
        record_strat(st_, cx_, s.score, 0.0, false, rank, loci, pcols);
        return;
      }
      if ((full || use_min) &&
          solver_.common_bound() * (1.0 + 1e-6) + 1e-9 + margin_ < cut) {
        ++st_.n_eval;
        ++st_.n_bound;
        return;
      }
      const StratScore s = strata_score(solver_.finish(), StrataScore::common);
      record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
      return;
    }
    const StratScore s = strata_score(
        solver_.solve(cells_.data(), S, K, ss.min_stratum_size), cx_.spec.strata_score);
    record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
  }

  // M18: flush with pruning (see FastScanner::flush_pruned); a candidate is skipped when
  // cx_.dead() holds for the prefix's live strata minus the strata its pairs mark.
  void flush_pruned() {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    const PairTable* pt = cx_.pairs;
    std::int64_t pcols[K], loci[K];
    const std::uint64_t* ptrs[K];
    for (int j = 0; j < K - 1; ++j) loci[j] = prefix_[j];
    walk_prefixes<K>(cx_, st_, group_, prefix_, nqp_, powc_, pcols,
                     [&](std::uint64_t qp) __attribute__((noinline)) {
      for (int j = 0; j < K - 1; ++j) ptrs[j] = cx_.bits.col(static_cast<std::size_t>(pcols[j]));
      const int d = kern_.set_prefix_checked(pcols, ptrs, cx_, [&](int j) -> std::uint64_t {
        return pt != nullptr ? pair_mask(*pt, pcols, loci, j, pcols[j], loci[j]) : 0;
      });
      if (d >= 0) return d;
      const std::uint64_t live = kern_.live();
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
          const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
          if (pt != nullptr &&
              cx_.dead(live & ~pair_mask(*pt, pcols, loci, K - 1, col, it.last))) {
            record_unid(st_, cx_, rank, loci, pcols);
            continue;
          }
          kern_.cells(cx_.bits.col(static_cast<std::size_t>(col)), cells_.data());
          score_cells(rank, loci, pcols);
        }
      }
      return -1;
    });
  }

  void flush() {
    if (prune_) {
      flush_gated();
      return;
    }
    flush_plain();
  }

  // M18: the pruned or the unpruned flush, as gate_ chooses.
  [[gnu::noinline]] void flush_gated() {
    const bool use = !cx_.prune_gate || gate_.pruned();
    if (use != last_pruned_) {
      kern_.invalidate();
      last_pruned_ = use;
    }
    const std::uint64_t n0 = st_.n_eval + st_.n_skip, p0 = st_.n_pruned;
    if (!gate_.sampling()) {  // run phase: no clock reads
      if (use) flush_pruned();
      else flush_plain();
      gate_.done(st_.n_eval + st_.n_skip - n0, 0, 0);
      return;
    }
    const std::int64_t t0 = PruneGate::clock();
    if (use) flush_pruned();
    else flush_plain();
    gate_.done(st_.n_eval + st_.n_skip - n0, st_.n_pruned - p0, PruneGate::clock() - t0);
  }

  // The unpruned flush (the pre-M18 flush body, unchanged).
  [[gnu::always_inline]] inline void flush_plain() {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    const SampleStrata& ss = *cx_.ss;
    const int S = ss.n_strata();
    std::int64_t pcols[K], loci[K];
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
      kern_.set_prefix(pcols, ptrs);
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
          const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
          kern_.cells(cx_.bits.col(static_cast<std::size_t>(col)), cells_.data());
          if (cx_.spec.strata_score == StrataScore::contrast) {  // M9
            contrast_candidate(cx_, st_, cells_.data(), K, csolver_, bound_, margin_, rank, loci,
                               pcols);
            continue;
          }
          const int n_inf = StratSolver::n_informative(cells_.data(), S, K, ss.min_stratum_size);
          if (n_inf == 0) {
            record_strat(st_, cx_, 0.0, 0.0, true, rank, loci, pcols);
            continue;
          }
          if (tarone_) tarone_strata(st_, cells_.data(), S, K, ss.min_stratum_size);  // M12
          if (bound_) {
            // No histogram: only the score matters. Stage 1: cheap bounds on g2_sum; stage 2
            // (after the per-stratum null fits): common -> concavity bound on g2_common;
            // sum -> the score itself (it needs only g2_sum and n_informative).
            const bool full = st_.top.full();
            const bool use_min = cx_.spec.has_min_score;
            const double cut = !(full || use_min) ? -std::numeric_limits<double>::infinity()
                               : full ? (use_min ? std::max(st_.top.worst_score(), cx_.spec.min_score)
                                                 : st_.top.worst_score())
                                      : cx_.spec.min_score;
            if (full || use_min) {
              double U = score_bound(false, n_inf);
              if (!(U < cut)) U = score_bound(true, n_inf);
              if (U < cut) {
                ++st_.n_eval;
                ++st_.n_bound;
                continue;
              }
            }
            solver_.prepare(cells_.data(), S, K, ss.min_stratum_size);
            if (cx_.spec.strata_score == StrataScore::sum_p) {
              StratG2Result r;
              r.g2_sum = solver_.g2_sum();
              r.n_informative = n_inf;
              const StratScore s = strata_score(r, StrataScore::sum_p);
              record_strat(st_, cx_, s.score, 0.0, false, rank, loci, pcols);
              continue;
            }
            if ((full || use_min) &&
                solver_.common_bound() * (1.0 + 1e-6) + 1e-9 + margin_ < cut) {
              ++st_.n_eval;
              ++st_.n_bound;
              continue;
            }
            const StratScore s = strata_score(solver_.finish(), StrataScore::common);
            record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
            continue;
          }
          const StratScore s = strata_score(
              solver_.solve(cells_.data(), S, K, ss.min_stratum_size), cx_.spec.strata_score);
          record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
        }
      }
    }
  }

  const ScanContext& cx_;
  ThreadState& st_;
  StratPrefixKernel<K> kern_;
  std::vector<std::int64_t> cells_;  // [n_strata][2^K]; inactive rows stay zero
  StratSolver solver_;
  ContrastSolver csolver_;  // M9
  std::uint64_t nqp_ = 1;
  bool bound_ = false;
  bool tarone_ = false;
  bool prune_ = false;
  PruneGate gate_;
  bool last_pruned_ = true;
  double margin_ = 0.0;
  std::uint64_t powc_[K] = {};
  std::int64_t prefix_[K] = {};
  std::vector<Item> group_;
};

template <int K>
void run_fast_strata(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    StratFastScanner<K> sc(cx, st);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      sc.anchor(a1);
      flush_strat(cx, st, a1);
    }
  }
}

void run_simple_strata(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    std::vector<std::int64_t> cells(static_cast<std::size_t>(cx.ss->n_strata()) << cx.k, 0);
    StratSolver solver;
    ContrastSolver csolver;
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      simple_anchor_strata(cx, st, a1, cells, solver, csolver);
      flush_strat(cx, st, a1);
    }
  }
}

template <int K>
void run_fast(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    FastScanner<K> sc(cx, st);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      sc.anchor(a1);
      flush_strat(cx, st, a1);
    }
  }
}

void run_simple(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      simple_anchor(cx, st, a1);
      flush_strat(cx, st, a1);
    }
  }
}

// ===========================================================================
// M7.3 complete-case counting (spec §16.5). Separate code path: the scanners above are not
// touched, and nothing here runs unless ScanSpec::presence is set. Unstratified scans use a
// one-range layout (words [0, used_words), size M, minimum min_complete), so the
// unstratified case is literally the one-stratum case. Both paths compute identical integer
// tables (per stratum) and score them with the same functions (cc_score unstratified,
// strata_score(StratSolver::solve(...)) with strata), so results are identical across
// paths and thread counts.
// ===========================================================================

// acc[T] = popcount(buf_row[T] & v) over words [w0, w1), T < H (buf word-major, H per word).
// Same reduction as StratPrefixKernel::range_counts.
template <int H>
inline void cc_range_counts(const std::uint64_t* __restrict buf, const std::uint64_t* __restrict v,
                            std::size_t w0, std::size_t w1, std::uint64_t* acc) {
#if HGSSE_AVX512_POPCNT
  if constexpr (H >= 8) {
    constexpr int R = H / 8;
    __m512i a[R];
    for (int r = 0; r < R; ++r) a[r] = _mm512_setzero_si512();
    for (std::size_t w = w0; w < w1; ++w) {
      const __m512i vw = _mm512_set1_epi64(static_cast<long long>(v[w]));
      const std::uint64_t* row = buf + w * H;
      for (int r = 0; r < R; ++r)
        a[r] = _mm512_add_epi64(a[r], _mm512_popcnt_epi64(_mm512_and_si512(
                                          _mm512_loadu_si512(row + 8 * r), vw)));
    }
    for (int r = 0; r < R; ++r) _mm512_storeu_si512(acc + 8 * r, a[r]);
  } else {
    constexpr int G = 8 / H;
    alignas(64) long long idx_arr[8];
    for (int l = 0; l < 8; ++l) idx_arr[l] = l / H;
    const __m512i idx = _mm512_load_si512(idx_arr);
    __m512i a = _mm512_setzero_si512();
    for (std::size_t w = w0; w < w1; w += G) {
      const std::size_t rem = w1 - w;
      const unsigned mk = rem >= static_cast<std::size_t>(G) ? (1u << G) - 1 : (1u << rem) - 1;
      const __m512i vv = _mm512_maskz_loadu_epi64(static_cast<__mmask8>(mk), v + w);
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
  for (std::size_t w = w0; w < w1; ++w) {
    const std::uint64_t vw = v[w];
    const std::uint64_t* row = buf + w * H;
    for (int T = 0; T < H; ++T) acc[T] += static_cast<std::uint64_t>(std::popcount(row[T] & vw));
  }
#endif
}

// Prefix kernel for complete-case counting. Buffer (word-major over the active ranges):
//   row[T] = AND_{j in T} v_j AND AND_{j in prefix, j not in T} p_j   (T < H = 2^(K-1)),
// i.e. the prefix AND-monomials restricted to the prefix's complete set (row[0] = AND of the
// prefix presence columns). For a last site with presence p and value v:
//   N(T) = popcount(row[T] & p),  N(T | last) = popcount(row[T] & v).
// The presence half is shared by every channel of the last locus (pres_counts once per
// last locus), so per candidate the cost is H popcount-reductions for c > 1 and 2H for c = 1.
template <int K>
class CCPrefixKernel {
 public:
  static constexpr int H = 1 << (K - 1);
  static constexpr std::size_t kSlack = 8;

  CCPrefixKernel(const SampleStrata& lay, const std::vector<int>& active)
      : lay_(lay), active_(active) {
    std::size_t nw = 0;
    for (int h : active_)
      nw = std::max(nw, static_cast<std::size_t>(lay.word_off[h] + lay.n_words[h]));
    buf_.assign((nw + kSlack) * H, 0);
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
  }

  void set_prefix(const std::int64_t* col_ids, const std::uint64_t* const* vptr,
                  const std::uint64_t* const* pptr) {
    bool same = true;
    for (int j = 0; j < K - 1; ++j) same = same && cur_[j] == col_ids[j];
    if (same) return;
    for (int j = 0; j < K - 1; ++j) cur_[j] = col_ids[j];
    std::uint64_t* __restrict buf = buf_.data();
    for (int h : active_) {
      const std::size_t w0 = static_cast<std::size_t>(lay_.word_off[h]);
      const std::size_t w1 = w0 + static_cast<std::size_t>(lay_.n_words[h]);
      for (std::size_t w = w0; w < w1; ++w) {
        std::uint64_t* row = buf + w * H;
        row[0] = ~std::uint64_t{0};
        for (int j = 0; j < K - 1; ++j) {
          const std::uint64_t vw = vptr[j][w], pw = pptr[j][w];
          const int lo = 1 << j;
          for (int T = 0; T < lo; ++T) {
            row[T | lo] = row[T] & vw;
            row[T] &= pw;
          }
        }
      }
    }
  }

  // M18 pruning variant of set_prefix. The buffer cannot be rebuilt incrementally (each site
  // also masks the lower half with its presence), so a changed prefix is rebuilt from site
  // 0, one site at a time: before site j >= 1, pair_mask_fn(j) removes slots; after it, if
  // check_tables, popcount(row[T]) for T < 2^(j+1) are the AND-monomials of sites 0..j over
  // their complete set, and a slot whose table has an empty cell or a total below the
  // minimum is removed (every extension's complete set is a subset, so its cells and total
  // can only be smaller). Returns the first depth d with cx.dead(live) or -1 (built, as
  // set_prefix would). A later call whose sites 0..d are unchanged returns d at once.
  template <class PairMaskFn>
  int set_prefix_checked(const std::int64_t* col_ids, const std::uint64_t* const* vptr,
                         const std::uint64_t* const* pptr, const ScanContext& cx,
                         bool check_tables, PairMaskFn&& pair_mask_fn, bool* table_dead) {
    *table_dead = false;
    int j0 = 0;
    while (j0 < K - 1 && cur_[j0] == col_ids[j0]) ++j0;
    if (dead_ >= 0) {
      if (j0 > dead_) return dead_;
      dead_ = -1;
    }
    if (j0 == K - 1) return -1;
    std::uint64_t* __restrict buf = buf_.data();
    std::uint64_t live = cx.all_slots;
    for (int j = 0; j < K - 1; ++j) {
      cur_[j] = col_ids[j];
      if (j > 0) {
        live &= ~pair_mask_fn(j);
        if (cx.dead(live)) return mark_dead(j);
      }
      const int lo = 1 << j;
      const int S = lo << 1;
      for (std::size_t s = 0; s < active_.size(); ++s) {
        const int h = active_[s];
        const std::size_t w0 = static_cast<std::size_t>(lay_.word_off[h]);
        const std::size_t w1 = w0 + static_cast<std::size_t>(lay_.n_words[h]);
        const std::uint64_t* __restrict v = vptr[j];
        const std::uint64_t* __restrict p = pptr[j];
        const std::uint64_t bit = std::uint64_t{1} << s;
        if (check_tables && (live & bit)) {
          std::uint64_t acc[H] = {};
          for (std::size_t w = w0; w < w1; ++w) {
            std::uint64_t* row = buf + w * H;
            if (j == 0) row[0] = ~std::uint64_t{0};
            const std::uint64_t vw = v[w], pw = p[w];
            for (int T = 0; T < lo; ++T) {
              row[T | lo] = row[T] & vw;
              row[T] &= pw;
              acc[T] += static_cast<std::uint64_t>(std::popcount(row[T]));
              acc[T | lo] += static_cast<std::uint64_t>(std::popcount(row[T | lo]));
            }
          }
          std::int64_t t[H] = {};
          for (int T = 0; T < S; ++T) t[T] = static_cast<std::int64_t>(acc[T]);
          const std::int64_t n = t[0];
          for (int b = 0; b <= j; ++b) {
            const int bb = 1 << b;
            for (int T = 0; T < S; ++T)
              if (!(T & bb)) t[T] -= t[T | bb];
          }
          bool empty = n <= 0 || n < lay_.min_stratum_size;
          for (int T = 0; T < S; ++T) empty = empty || t[T] == 0;
          if (empty) {
            live &= ~bit;
            *table_dead = true;
          }
        } else {
          for (std::size_t w = w0; w < w1; ++w) {
            std::uint64_t* row = buf + w * H;
            if (j == 0) row[0] = ~std::uint64_t{0};
            const std::uint64_t vw = v[w], pw = p[w];
            for (int T = 0; T < lo; ++T) {
              row[T | lo] = row[T] & vw;
              row[T] &= pw;
            }
          }
        }
      }
      if (cx.dead(live)) return mark_dead(j);
    }
    live_ = live;
    return -1;
  }
  std::uint64_t live() const noexcept { return live_; }

  // Presence half for a last locus: np[h * H + T] = N(T) for the active strata.
  void pres_counts(const std::uint64_t* p, std::int64_t* np) const {
    alignas(64) std::uint64_t acc[H < 8 ? 8 : H];
    for (int h : active_) {
      const std::size_t w0 = static_cast<std::size_t>(lay_.word_off[h]);
      cc_range_counts<H>(buf_.data(), p, w0, w0 + static_cast<std::size_t>(lay_.n_words[h]), acc);
      std::int64_t* o = np + static_cast<std::size_t>(h) * H;
      for (int T = 0; T < H; ++T) o[T] = static_cast<std::int64_t>(acc[T]);
    }
  }

  // Per-stratum complete-case cell tables (rows of 2^K) of the active strata for a last
  // value column v with presence half np (from pres_counts); other rows untouched.
  void cells(const std::uint64_t* v, const std::int64_t* np, std::int64_t* out) const {
    alignas(64) std::uint64_t acc[H < 8 ? 8 : H];
    for (int h : active_) {
      const std::size_t w0 = static_cast<std::size_t>(lay_.word_off[h]);
      cc_range_counts<H>(buf_.data(), v, w0, w0 + static_cast<std::size_t>(lay_.n_words[h]), acc);
      std::int64_t* n = out + (static_cast<std::size_t>(h) << K);
      const std::int64_t* p = np + static_cast<std::size_t>(h) * H;
      for (int T = 0; T < H; ++T) {
        n[T] = p[T];
        n[H | T] = static_cast<std::int64_t>(acc[T]);
      }
      mobius_superset_k<K>(n);
    }
  }

 public:
  // M18: see PrefixKernel::invalidate.
  void invalidate() noexcept {
    for (int j = 0; j < K - 1; ++j) cur_[j] = -1;
    dead_ = -1;
  }

 private:
  int mark_dead(int j) {
    dead_ = j;
    for (int i = j + 1; i < K - 1; ++i) cur_[i] = -1;
    return j;
  }

  const SampleStrata& lay_;
  const std::vector<int>& active_;
  std::vector<std::uint64_t> buf_;
  std::int64_t cur_[K > 1 ? K - 1 : 1];
  int dead_ = -1;
  std::uint64_t live_ = 0;
};

template <int K>
class CCFastScanner {
 public:
  CCFastScanner(const ScanContext& cx, ThreadState& st)
      : cx_(cx), st_(st), strat_(cx.ss != nullptr), lay_(strat_ ? *cx.ss : cx.cc_layout),
        kern_(lay_, cx.ss_active),
        cells_(static_cast<std::size_t>(lay_.n_strata()) << K, 0),
        np_(static_cast<std::size_t>(lay_.n_strata()) << (K - 1), 0) {
    nqp_ = 1;
    for (int j = 0; j < K - 1; ++j) nqp_ *= static_cast<std::uint64_t>(cx.c);
    bound_ = cx.spec.g2_bound_skip && !cx.spec.histogram && !cx.spec.stratified_histogram;
    tarone_ = cx.spec.tarone_full;
    // Bounds are functions of the integer table only (valid for any table total); the
    // rounding margin uses the full M >= every complete count, so it stays conservative.
    margin_ = 1e-11 * static_cast<double>(cx.M);
    prune_ = cx.prune;
    powc_[0] = 1;
    for (int j = 1; j < K; ++j) powc_[j] = powc_[j - 1] * static_cast<std::uint64_t>(cx.c);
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

  double cut() const {
    const bool full = st_.top.full();
    const bool use_min = cx_.spec.has_min_score;
    if (!(full || use_min)) return -std::numeric_limits<double>::infinity();
    return full ? (use_min ? std::max(st_.top.worst_score(), cx_.spec.min_score)
                           : st_.top.worst_score())
                : cx_.spec.min_score;
  }

  // Unstratified: score the single table (one-range layout, row 0).
  void score_plain(std::uint64_t rank, const std::int64_t* loci, const std::int64_t* pcols) {
    const std::int64_t* cells = cells_.data();
    if (!table_informative(cells, K, lay_.min_stratum_size)) {
      record_strat(st_, cx_, 0.0, 0.0, true, rank, loci, pcols);
      return;
    }
    if (tarone_) tarone_plain(st_, cells, K);  // M12
    if (bound_ && (st_.top.full() || cx_.spec.has_min_score)) {
      const double c0 = cut();
      double U = g2_upper_bound(cells, K) * (1.0 + 1e-6) + 1e-9 + margin_;
      if (!(U < c0)) U = g2_upper_bound_refined(cells, K) * (1.0 + 1e-6) + 1e-9 + margin_;
      if (U < c0) {
        ++st_.n_eval;
        ++st_.n_bound;
        return;
      }
    }
    const Score s = metric_score(Metric::g2, cells, K);
    record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
  }

  double strat_score_bound(bool refined, int n_inf) const {
    const double U = g2_stratified_upper_bound(cells_.data(), lay_.n_strata(), K,
                                               lay_.min_stratum_size, refined) *
                         (1.0 + 1e-6) + 1e-9 + margin_;
    if (cx_.spec.strata_score == StrataScore::common) return U;
    if (!(U < std::numeric_limits<double>::infinity())) return U;
    const double lp = chi2_log10_sf(U, n_inf);
    return (lp < 0.0 ? -lp : 0.0) * (1.0 + 1e-9) + 1e-9;
  }

  // With sample strata: identical logic to StratFastScanner (per-stratum tables are the
  // complete-case ones; informative uses the complete counts).
  void score_strata(std::uint64_t rank, const std::int64_t* loci, const std::int64_t* pcols) {
    if (cx_.spec.strata_score == StrataScore::contrast) {  // M9
      contrast_candidate(cx_, st_, cells_.data(), K, csolver_, bound_, margin_, rank, loci, pcols);
      return;
    }
    const int S = lay_.n_strata();
    const std::int64_t mins = lay_.min_stratum_size;
    const int n_inf = StratSolver::n_informative(cells_.data(), S, K, mins);
    if (n_inf == 0) {
      record_strat(st_, cx_, 0.0, 0.0, true, rank, loci, pcols);
      return;
    }
    if (tarone_) tarone_strata(st_, cells_.data(), S, K, mins);  // M12
    if (bound_) {
      const bool gate = st_.top.full() || cx_.spec.has_min_score;
      const double c0 = cut();
      if (gate) {
        double U = strat_score_bound(false, n_inf);
        if (!(U < c0)) U = strat_score_bound(true, n_inf);
        if (U < c0) {
          ++st_.n_eval;
          ++st_.n_bound;
          return;
        }
      }
      solver_.prepare(cells_.data(), S, K, mins);
      if (cx_.spec.strata_score == StrataScore::sum_p) {
        StratG2Result r;
        r.g2_sum = solver_.g2_sum();
        r.n_informative = n_inf;
        const StratScore s = strata_score(r, StrataScore::sum_p);
        record_strat(st_, cx_, s.score, 0.0, false, rank, loci, pcols);
        return;
      }
      if (gate && solver_.common_bound() * (1.0 + 1e-6) + 1e-9 + margin_ < c0) {
        ++st_.n_eval;
        ++st_.n_bound;
        return;
      }
      const StratScore s = strata_score(solver_.finish(), StrataScore::common);
      record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
      return;
    }
    const StratScore s =
        strata_score(solver_.solve(cells_.data(), S, K, mins), cx_.spec.strata_score);
    record_strat(st_, cx_, s.score, s.hist_value, false, rank, loci, pcols);
  }

  // M18: the prefix table checks cost extra popcounts here (the unpruned kernel computes
  // none); they are switched off for 4096 prefixes whenever fewer than 1 % of the last 256
  // checked prefixes died by a table check. Never changes results, only the work.
  bool gate_on() {
    if (gate_off_ > 0) {
      --gate_off_;
      return false;
    }
    return true;
  }
  void gate_result(bool hit) {
    ++gate_n_;
    gate_hit_ += hit ? 1u : 0u;
    if (gate_n_ == 256) {
      if (gate_hit_ * 100 < gate_n_) gate_off_ = 4096;
      gate_n_ = gate_hit_ = 0;
    }
  }

  void flush_pruned() {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    const BitMatrix& pres = *cx_.pres;
    const PairTable* pt = cx_.pairs;
    std::int64_t pcols[K], loci[K];
    const std::uint64_t* vptr[K];
    const std::uint64_t* pptr[K];
    for (int j = 0; j < K - 1; ++j) {
      loci[j] = prefix_[j];
      pptr[j] = pres.col(static_cast<std::size_t>(prefix_[j]));
    }
    walk_prefixes<K>(cx_, st_, group_, prefix_, nqp_, powc_, pcols,
                     [&](std::uint64_t qp) __attribute__((noinline)) {
      for (int j = 0; j < K - 1; ++j) vptr[j] = cx_.bits.col(static_cast<std::size_t>(pcols[j]));
      const bool check = gate_on();
      bool table_dead = false;
      const int d = kern_.set_prefix_checked(
          pcols, vptr, pptr, cx_, check,
          [&](int j) -> std::uint64_t {
            return pt != nullptr ? pair_mask(*pt, pcols, loci, j, pcols[j], loci[j]) : 0;
          },
          &table_dead);
      if (check) gate_result(table_dead);
      if (d >= 0) return d;
      const std::uint64_t live = kern_.live();
      const std::uint64_t rank_q0 = qp * static_cast<std::uint64_t>(c);
      for (const Item& it : group_) {
        loci[K - 1] = it.last;
        const std::uint64_t rank_base = it.base * nq + rank_q0;
        bool have_pres = false;
        for (std::int64_t ch = 0; ch < c; ++ch) {
          const std::int64_t col = it.last * c + ch;
          if (!cx_.valid[col]) {
            ++st_.n_skip;
            continue;
          }
          pcols[K - 1] = col;
          const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
          if (pt != nullptr &&
              cx_.dead(live & ~pair_mask(*pt, pcols, loci, K - 1, col, it.last))) {
            record_unid(st_, cx_, rank, loci, pcols);
            continue;
          }
          if (!have_pres) {
            kern_.pres_counts(pres.col(static_cast<std::size_t>(it.last)), np_.data());
            have_pres = true;
          }
          kern_.cells(cx_.bits.col(static_cast<std::size_t>(col)), np_.data(), cells_.data());
          if (strat_) score_strata(rank, loci, pcols);
          else score_plain(rank, loci, pcols);
        }
      }
      return -1;
    });
  }

  void flush() {
    if (prune_) {
      flush_gated();
      return;
    }
    flush_plain();
  }

  // M18: the pruned or the unpruned flush, as gate_ chooses.
  [[gnu::noinline]] void flush_gated() {
    const bool use = !cx_.prune_gate || gate_.pruned();
    if (use != last_pruned_) {
      kern_.invalidate();
      last_pruned_ = use;
    }
    const std::uint64_t n0 = st_.n_eval + st_.n_skip, p0 = st_.n_pruned;
    if (!gate_.sampling()) {  // run phase: no clock reads
      if (use) flush_pruned();
      else flush_plain();
      gate_.done(st_.n_eval + st_.n_skip - n0, 0, 0);
      return;
    }
    const std::int64_t t0 = PruneGate::clock();
    if (use) flush_pruned();
    else flush_plain();
    gate_.done(st_.n_eval + st_.n_skip - n0, st_.n_pruned - p0, PruneGate::clock() - t0);
  }

  // The unpruned flush (the pre-M18 flush body, unchanged).
  [[gnu::always_inline]] inline void flush_plain() {
    const std::int64_t c = cx_.c;
    const std::uint64_t nq = cx_.lay.nq;
    const BitMatrix& pres = *cx_.pres;
    std::int64_t pcols[K], loci[K];
    const std::uint64_t* vptr[K];
    const std::uint64_t* pptr[K];
    for (int j = 0; j < K - 1; ++j) {
      loci[j] = prefix_[j];
      pptr[j] = pres.col(static_cast<std::size_t>(prefix_[j]));
    }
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
      for (int j = 0; j < K - 1; ++j) vptr[j] = cx_.bits.col(static_cast<std::size_t>(pcols[j]));
      kern_.set_prefix(pcols, vptr, pptr);
      const std::uint64_t rank_q0 = qp * static_cast<std::uint64_t>(c);
      for (const Item& it : group_) {
        loci[K - 1] = it.last;
        const std::uint64_t rank_base = it.base * nq + rank_q0;
        bool have_pres = false;
        for (std::int64_t ch = 0; ch < c; ++ch) {
          const std::int64_t col = it.last * c + ch;
          if (!cx_.valid[col]) {
            ++st_.n_skip;
            continue;
          }
          if (!have_pres) {
            kern_.pres_counts(pres.col(static_cast<std::size_t>(it.last)), np_.data());
            have_pres = true;
          }
          pcols[K - 1] = col;
          const std::uint64_t rank = rank_base + static_cast<std::uint64_t>(ch);
          kern_.cells(cx_.bits.col(static_cast<std::size_t>(col)), np_.data(), cells_.data());
          if (strat_) score_strata(rank, loci, pcols);
          else score_plain(rank, loci, pcols);
        }
      }
    }
  }

  const ScanContext& cx_;
  ThreadState& st_;
  const bool strat_;
  const SampleStrata& lay_;
  CCPrefixKernel<K> kern_;
  std::vector<std::int64_t> cells_;  // [n_strata][2^K]; inactive rows stay zero
  std::vector<std::int64_t> np_;     // [n_strata][2^(K-1)] presence half of the last locus
  StratSolver solver_;
  ContrastSolver csolver_;  // M9
  std::uint64_t nqp_ = 1;
  bool bound_ = false;
  bool tarone_ = false;
  bool prune_ = false;
  PruneGate gate_;
  bool last_pruned_ = true;
  double margin_ = 0.0;
  std::uint64_t powc_[K] = {};
  std::uint32_t gate_n_ = 0, gate_hit_ = 0, gate_off_ = 0;
  std::int64_t prefix_[K] = {};
  std::vector<Item> group_;
};

void simple_anchor_cc(const ScanContext& cx, ThreadState& st, std::int64_t a1,
                      std::vector<std::int64_t>& cells, StratSolver& solver,
                      ContrastSolver& csolver) {
  const std::uint64_t nq = cx.lay.nq;
  const std::uint64_t lo = static_cast<std::uint64_t>(a1) * cx.lay.per_anchor;
  const std::uint64_t hi = lo + cx.lay.per_anchor;
  const int k = cx.k;
  const std::uint64_t c = static_cast<std::uint64_t>(cx.c);
  const SampleStrata& lay = cx.ss ? *cx.ss : cx.cc_layout;
  std::int64_t loci[kMaxK], cols[kMaxK];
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
      cell_tables_stratified_cc(cx.bits, *cx.pres, cx.c, lay, cols, k, cells.data(), false);
      if (cx.ss && cx.spec.strata_score == StrataScore::contrast) {  // M9
        const StratScore s =
            contrast_score(csolver.solve(cells.data(), lay, k, nullptr, contrast_need_z(cx.spec)));
        record_strat(st, cx, s.score, s.hist_value, s.n_informative < 2, base + q, loci, cols);
      } else if (cx.ss) {
        const StratScore s = strata_score(
            solver.solve(cells.data(), lay.n_strata(), k, lay.min_stratum_size),
            cx.spec.strata_score);
        if (cx.spec.tarone_full && s.n_informative > 0)  // M12
          tarone_strata(st, cells.data(), lay.n_strata(), k, lay.min_stratum_size);
        record_strat(st, cx, s.score, s.hist_value, s.n_informative == 0, base + q, loci, cols);
      } else {
        bool inf = false;
        const Score s = cc_score(cells.data(), k, lay.min_stratum_size, &inf);
        if (cx.spec.tarone_full && inf) tarone_plain(st, cells.data(), k);  // M12
        record_strat(st, cx, s.score, s.hist_value, !inf, base + q, loci, cols);
      }
    }
  }
}

template <int K>
void run_fast_cc(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    CCFastScanner<K> sc(cx, st);
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      sc.anchor(a1);
      flush_strat(cx, st, a1);
    }
  }
}

void run_simple_cc(const ScanContext& cx, std::vector<ThreadState>& states, int nt) {
  const std::int64_t L = cx.lay.L;
  const int S = cx.ss ? cx.ss->n_strata() : 1;
#pragma omp parallel num_threads(nt)
  {
    ThreadState& st = states[static_cast<std::size_t>(omp_get_thread_num())];
    std::vector<std::int64_t> cells(static_cast<std::size_t>(S) << cx.k, 0);
    StratSolver solver;
    ContrastSolver csolver;
#pragma omp for schedule(dynamic, 1)
    for (std::int64_t a1 = 0; a1 < L; ++a1) {
      simple_anchor_cc(cx, st, a1, cells, solver, csolver);
      flush_strat(cx, st, a1);
    }
  }
}

// ===========================================================================
// M18 pair table (see PairTable). Built only for k >= 3 and only when a sample of its
// entries shows that pairs with an empty cell are not rare; never changes results.
// ===========================================================================
inline constexpr double kPairMinShare = 0.002;     // sampled share of killing pairs
inline constexpr std::size_t kPairSample = 4096;    // sampled entries
inline constexpr std::size_t kPairMaxBytes = std::size_t{1} << 28;

// Slot-dead mask of the pair (column a at locus la, column b at locus lb).
std::uint64_t pair_dead_mask(const ScanContext& cx, const SampleStrata* lay, std::int64_t a,
                             std::int64_t la, std::int64_t b, std::int64_t lb) {
  const std::uint64_t* va = cx.bits.col(static_cast<std::size_t>(a));
  const std::uint64_t* vb = cx.bits.col(static_cast<std::size_t>(b));
  const std::uint64_t* pa = cx.pres ? cx.pres->col(static_cast<std::size_t>(la)) : nullptr;
  const std::uint64_t* pb = cx.pres ? cx.pres->col(static_cast<std::size_t>(lb)) : nullptr;
  const std::size_t ns = lay ? cx.ss_active.size() : 1;
  std::uint64_t mask = 0;
  for (std::size_t s = 0; s < ns; ++s) {
    std::size_t w0 = 0, w1 = cx.nw;
    std::int64_t n = cx.M, min_size = 0;
    if (lay) {
      const int h = cx.ss_active[s];
      w0 = static_cast<std::size_t>(lay->word_off[h]);
      w1 = w0 + static_cast<std::size_t>(lay->n_words[h]);
      n = lay->size[h];
      min_size = lay->min_stratum_size;
    }
    std::uint64_t n11 = 0, na = 0, nb = 0, nn = 0;
    if (pa) {
      for (std::size_t w = w0; w < w1; ++w) {
        n11 += static_cast<std::uint64_t>(std::popcount(va[w] & vb[w]));
        na += static_cast<std::uint64_t>(std::popcount(va[w] & pb[w]));
        nb += static_cast<std::uint64_t>(std::popcount(vb[w] & pa[w]));
        nn += static_cast<std::uint64_t>(std::popcount(pa[w] & pb[w]));
      }
      n = static_cast<std::int64_t>(nn);
    } else {
      for (std::size_t w = w0; w < w1; ++w) {
        n11 += static_cast<std::uint64_t>(std::popcount(va[w] & vb[w]));
        na += static_cast<std::uint64_t>(std::popcount(va[w]));
        nb += static_cast<std::uint64_t>(std::popcount(vb[w]));
      }
    }
    const std::int64_t c11 = static_cast<std::int64_t>(n11);
    const std::int64_t c10 = static_cast<std::int64_t>(na) - c11;
    const std::int64_t c01 = static_cast<std::int64_t>(nb) - c11;
    const std::int64_t c00 = n - static_cast<std::int64_t>(na) - static_cast<std::int64_t>(nb) + c11;
    if (n <= 0 || n < min_size || c11 == 0 || c10 == 0 || c01 == 0 || c00 == 0)
      mask |= std::uint64_t{1} << s;
  }
  return mask;
}

// Builds *out and returns true if the pair rule is worth using (see kPairMinShare).
bool build_pairs(const ScanContext& cx, int nt, PairTable& out) {
  if (cx.k < 3) return false;
  const Topology& topo = cx.topo;
  const std::int64_t L = cx.lay.L, c = cx.c;
  // Within-block locus offsets of the topology.
  std::vector<char> seen;
  for (int b = 0; b < topo.n_blocks(); ++b) {
    const PatternTable& P = topo.patterns(b);
    const int w = P.width();
    if (w == 0) continue;
    for (std::int64_t p = 0; p < P.rows(); ++p) {
      const std::int64_t* row = P.row(p);
      for (int j = 0; j < w; ++j) {
        const std::int64_t hi = row[j];
        if (hi >= L) continue;
        if (static_cast<std::int64_t>(seen.size()) <= hi) seen.resize(static_cast<std::size_t>(hi) + 1, 0);
        seen[static_cast<std::size_t>(hi)] = 1;  // pair (anchor, site j)
        for (int i = 0; i < j; ++i) seen[static_cast<std::size_t>(hi - row[i])] = 1;
      }
    }
  }
  std::vector<std::int64_t> offs;
  for (std::size_t d = 1; d < seen.size(); ++d)
    if (seen[d]) offs.push_back(static_cast<std::int64_t>(d));
  if (offs.empty()) return false;
  const std::size_t ns = cx.ss ? cx.ss_active.size() : (cx.pres ? cx.ss_active.size() : 1);
  const bool wide = ns > 8;
  const std::size_t bytes = wide ? 8 : 1;
  const std::size_t n_cols = cx.bits.n_cols();
  // Keep the smallest offsets within the memory cap.
  std::size_t n_off = offs.size();
  while (n_off > 0 && n_cols * n_off * static_cast<std::size_t>(c) * bytes > kPairMaxBytes) --n_off;
  if (n_off == 0) return false;
  offs.resize(n_off);
  const SampleStrata* lay = cx.ss ? cx.ss : (cx.pres ? &cx.cc_layout : nullptr);

  // Sample: share of entries whose pair alone makes a candidate untestable.
  std::vector<std::int64_t> vcols;
  for (std::size_t a = 0; a < n_cols; ++a)
    if (cx.valid[a]) vcols.push_back(static_cast<std::int64_t>(a));
  if (vcols.empty()) return false;
  std::uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next = [&rng]() {
    rng += 0x9E3779B97F4A7C15ull;
    std::uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  std::size_t n_s = 0, n_kill = 0;
  for (std::size_t t = 0; t < 4 * kPairSample && n_s < kPairSample; ++t) {
    const std::int64_t a = vcols[next() % vcols.size()];
    const std::int64_t la = a / c;
    const std::int64_t lb = la + offs[next() % n_off];
    if (lb >= L) continue;
    const std::int64_t b = lb * c + static_cast<std::int64_t>(next() % static_cast<std::uint64_t>(c));
    if (!cx.valid[b]) continue;
    ++n_s;
    if (cx.dead(cx.all_slots & ~pair_dead_mask(cx, lay, a, la, b, lb))) ++n_kill;
  }
  if (n_s == 0 || static_cast<double>(n_kill) < kPairMinShare * static_cast<double>(n_s))
    return false;

  out.c = c;
  out.Dmax = offs.back();
  out.n_off = static_cast<std::int64_t>(n_off);
  out.off_idx.assign(static_cast<std::size_t>(out.Dmax) + 1, -1);
  for (std::size_t i = 0; i < n_off; ++i) out.off_idx[static_cast<std::size_t>(offs[i])] = static_cast<std::int32_t>(i);
  out.wide = wide;
  const std::size_t n_entries = n_cols * n_off * static_cast<std::size_t>(c);
  if (wide) out.m64.assign(n_entries, 0);
  else out.m8.assign(n_entries, 0);
  const std::int64_t na = static_cast<std::int64_t>(vcols.size());
#pragma omp parallel for num_threads(nt) schedule(dynamic, 64)
  for (std::int64_t i = 0; i < na; ++i) {
    const std::int64_t a = vcols[static_cast<std::size_t>(i)];
    const std::int64_t la = a / c;
    for (std::size_t oi = 0; oi < n_off; ++oi) {
      const std::int64_t lb = la + offs[oi];
      if (lb >= L) break;
      for (std::int64_t ch = 0; ch < c; ++ch) {
        const std::int64_t b = lb * c + ch;
        if (!cx.valid[b]) continue;
        const std::uint64_t m = pair_dead_mask(cx, lay, a, la, b, lb);
        const std::size_t e = out.entry(a, static_cast<std::int32_t>(oi), b, lb);
        if (wide) out.m64[e] = m;
        else out.m8[e] = static_cast<std::uint8_t>(m);
      }
    }
  }
  return true;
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
                 static_cast<std::int64_t>(bits.M()), valid, colpop.data(), nullptr,
                 nullptr, 0, nullptr, {}, nullptr, {},
                 false, {}, 0, 1, false, {}, nullptr, true, {}, {}};
  if (spec.sample_strata) {
    if (spec.metric != Metric::g2)
      throw std::invalid_argument("sample strata need metric g2");
    validate_strata(bits, *spec.sample_strata);
    if ((spec.strata_score == StrataScore::contrast) != spec.sample_strata->has_groups())
      throw std::invalid_argument("strata_score 'contrast' needs (and needs only) contrast groups "
                                  "in the sample strata");
    cx.ss = spec.sample_strata;
    std::int64_t Mtot = 0;
    for (int h = 0; h < cx.ss->n_strata(); ++h) {
      Mtot += cx.ss->size[h];
      if (cx.ss->active(h)) cx.ss_active.push_back(h);
    }
    cx.M = Mtot;
  }

  std::vector<std::int64_t> strat, strat_unid;
  std::int64_t n_regions = 0;
  if (spec.stratified_histogram) {
    if (spec.strat_region_size < 1) throw std::invalid_argument("strat_region_size must be >= 1");
    if (spec.strat_n_maf_bins < 1 || spec.strat_n_maf_bins > 255)
      throw std::invalid_argument("strat_n_maf_bins must be in [1, 255]");
    if (!spec.strat_col_maf_bin) throw std::invalid_argument("strat_col_maf_bin is required");
    for (std::size_t j = 0; j < bits.n_cols(); ++j)
      if (spec.strat_col_maf_bin[j] >= spec.strat_n_maf_bins)
        throw std::invalid_argument("strat_col_maf_bin value out of range");
    for (std::size_t i = 1; i < spec.strat_span_edges.size(); ++i)
      if (spec.strat_span_edges[i] <= spec.strat_span_edges[i - 1])
        throw std::invalid_argument("strat_span_edges must be strictly ascending");
    n_regions = L == 0 ? 0 : (L + spec.strat_region_size - 1) / spec.strat_region_size;
    cx.strat_per_region = static_cast<std::size_t>(spec.strat_n_maf_bins) *
                          (spec.strat_span_edges.size() + 1) * kHistBins;
    const double total = static_cast<double>(n_regions) * static_cast<double>(cx.strat_per_region);
    if (total > static_cast<double>(std::int64_t{1} << 26))
      throw std::invalid_argument("stratified histogram too large (> 2^26 bins); use larger "
                                  "regions or fewer MAF / span bins");
    strat.assign(static_cast<std::size_t>(n_regions) * cx.strat_per_region, 0);
    cx.strat_global = strat.data();
    strat_unid.assign(static_cast<std::size_t>(n_regions) * (cx.strat_per_region / kHistBins), 0);
    cx.strat_unid = strat_unid.data();
  }

  std::vector<ThreadState> states;
  states.reserve(static_cast<std::size_t>(nt));
  for (int i = 0; i < nt; ++i) states.emplace_back(spec);

  // M12 full Tarone: ln(n!) table up to the largest possible cell, shortcut level
  // alpha / (rank-space size) (>= the final Tarone level, whose denominator is at most the
  // number of testable candidates).
  LnFact tarone_lf;
  if (spec.tarone_full) {
    if (spec.metric != Metric::g2) throw std::invalid_argument("tarone='full' needs metric g2");
    if (cx.ss && cx.ss->has_groups())
      throw std::invalid_argument("tarone='full' is not available for group contrasts");
    if (!(spec.tarone_alpha > 0.0 && spec.tarone_alpha < 1.0))
      throw std::invalid_argument("tarone_alpha must be in (0, 1)");
    tarone_lf = LnFact(std::min<std::int64_t>(cx.M, std::int64_t{1} << 22));
    const double ln_cut = std::log(spec.tarone_alpha) -
                          std::log(std::max<double>(1.0, static_cast<double>(cx.lay.total)));
    for (ThreadState& st : states) {
      st.thist.assign(static_cast<std::size_t>(kTaroneBins), 0);
      st.tev = TaroneEval(&tarone_lf, ln_cut);
    }
  }

  if (spec.presence) {  // M7.3 complete-case counting
    if (spec.metric != Metric::g2)
      throw std::invalid_argument("complete-case counting needs metric g2");
    if (spec.min_complete < 0) throw std::invalid_argument("min_complete must be >= 0");
    validate_presence(bits, *spec.presence, c);
    cx.pres = spec.presence;
    if (cx.ss) {
      validate_strata(*spec.presence, *cx.ss);
    } else {
      cx.cc_layout.word_off = {0};
      cx.cc_layout.n_words = {static_cast<std::int64_t>(bits.used_words())};
      cx.cc_layout.size = {static_cast<std::int64_t>(bits.M())};
      cx.cc_layout.min_stratum_size = spec.min_complete;
      if (cx.cc_layout.active(0)) cx.ss_active.push_back(0);
    }
  }

  // M18 pruning setup (fast path, metric g2, at most 64 counted strata).
  PairTable pairs;
  {
    const std::size_t n_slots = (cx.ss || cx.pres) ? cx.ss_active.size() : 1;
    cx.prune = spec.prune && spec.path == ScanPath::fast && spec.metric == Metric::g2 &&
               n_slots <= 64 && cx.lay.total > 0;
    if (cx.prune) {
      cx.all_slots = n_slots >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << n_slots) - 1;
      cx.bin0 = static_cast<std::size_t>(hist_bin(0.0));
      cx.nvalid.assign(static_cast<std::size_t>(L), 0);
      cx.vch_off.assign(static_cast<std::size_t>(L) + 1, 0);
      for (std::int64_t l = 0; l < L; ++l) {
        for (std::int64_t ch = 0; ch < c; ++ch)
          if (valid[l * c + ch]) {
            cx.nvalid[static_cast<std::size_t>(l)] += 1;
            cx.vch.push_back(static_cast<std::int32_t>(ch));
          }
        cx.vch_off[static_cast<std::size_t>(l) + 1] = static_cast<std::int32_t>(cx.vch.size());
      }
      if (cx.ss && cx.ss->has_groups()) {
        cx.contrast = true;
        std::vector<std::int32_t> compact(static_cast<std::size_t>(cx.ss->n_groups), -1);
        std::int32_t ng = 0;
        for (int h : cx.ss_active) {
          std::int32_t& g = compact[static_cast<std::size_t>(cx.ss->group[static_cast<std::size_t>(h)])];
          if (g < 0) g = ng++;
          cx.slot_group.push_back(g);
        }
      }
      if (build_pairs(cx, nt, pairs)) cx.pairs = &pairs;
      // testing switch: HGSSE_PRUNE_GATE=0 prunes every placement group (no cost gate)
      const char* g = std::getenv("HGSSE_PRUNE_GATE");
      cx.prune_gate = !(g != nullptr && g[0] == '0' && g[1] == '\0');
    }
  }

  if (cx.lay.total > 0 && cx.pres) {
    if (spec.path == ScanPath::simple) {
      run_simple_cc(cx, states, nt);
    } else {
      switch (k) {
        case 2: run_fast_cc<2>(cx, states, nt); break;
        case 3: run_fast_cc<3>(cx, states, nt); break;
        case 4: run_fast_cc<4>(cx, states, nt); break;
        case 5: run_fast_cc<5>(cx, states, nt); break;
        case 6: run_fast_cc<6>(cx, states, nt); break;
        default: throw std::invalid_argument("k must be in [2, 6]");
      }
    }
  } else if (cx.lay.total > 0 && cx.ss) {
    if (spec.path == ScanPath::simple) {
      run_simple_strata(cx, states, nt);
    } else {
      switch (k) {
        case 2: run_fast_strata<2>(cx, states, nt); break;
        case 3: run_fast_strata<3>(cx, states, nt); break;
        case 4: run_fast_strata<4>(cx, states, nt); break;
        case 5: run_fast_strata<5>(cx, states, nt); break;
        case 6: run_fast_strata<6>(cx, states, nt); break;
        default: throw std::invalid_argument("k must be in [2, 6]");
      }
    }
  } else if (cx.lay.total > 0) {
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
    res.n_unidentifiable += st.n_unident;
    res.n_pruned += st.n_pruned;
    if (spec.tarone_full) {  // M12
      if (res.tarone_hist.empty()) res.tarone_hist.assign(static_cast<std::size_t>(kTaroneBins), 0);
      for (int i = 0; i < kTaroneBins; ++i)
        res.tarone_hist[static_cast<std::size_t>(i)] += st.thist[static_cast<std::size_t>(i)];
      res.tarone_n_certain += st.t_certain;
      res.tarone_n_exact += st.t_exact;
      res.tarone_n_bound += st.t_bound;
    }
    if (spec.histogram)
      for (int i = 0; i < kHistBins; ++i) res.histogram[static_cast<std::size_t>(i)] += st.hist[static_cast<std::size_t>(i)];
  }
  res.hits = merged.sorted();
  res.pair_rule = cx.pairs != nullptr;
  if (spec.stratified_histogram) {
    res.strat_histogram = std::move(strat);
    res.strat_unidentifiable = std::move(strat_unid);
    res.strat_n_regions = n_regions;
    res.strat_n_maf_bins = spec.strat_n_maf_bins;
    res.strat_n_span_bins = static_cast<int>(spec.strat_span_edges.size() + 1);
  }
  res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace hgsse
