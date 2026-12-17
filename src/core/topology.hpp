// Topologies: blocks of offset-pattern tables, outer gap constraints, the canonical
// candidate order and its 64-bit rank (spec §5, conventions §12).
//
// The pure-Python oracle python/hgsse/reference.py (class Topology and the builders
// window / split / dilated / from_patterns) is the executable definition; this file
// reproduces it exactly:
//
//   * Block b has k_b sites and a pattern table of shape (P_b, k_b - 1): strictly increasing
//     positive offsets from the block anchor, rows unique and in lexicographic order. A
//     1-site block has the single empty row.
//   * Block b >= 1 has an outer gap constraint gap_min <= anchor_b - last_site_{b-1} <= gap_max
//     (gap_min >= 1, gap_max unbounded when kUnbounded).
//   * Rank: mixed-radix number with digits (most significant first)
//         a_1 in [0,L), p_1 in [0,P_1), {g_b in [0,G_b), p_b in [0,P_b)} for b >= 2, q in [0,c^k)
//     with a_b = last_site_{b-1} + gap_min_b + g_b and
//         G_b = max(0, min(gap_max_b or L-1, L-1) - gap_min_b + 1).
//     The rank space is the full product (holes included); a digit tuple is a hole iff the
//     last site of some block is >= L. Rank spaces >= 2^63 are rejected (std::overflow_error).
//   * Channel digits: digit_j(q) = (q / c^(k-1-j)) % c (site 0 most significant);
//     column_j = locus_j * c + digit_j(q).
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace hgsse {

inline constexpr int kMaxK = 6;
inline constexpr int kMaxBlocks = 3;
inline constexpr std::int64_t kDefaultMaxPatternRows = 5'000'000;
inline constexpr std::int64_t kUnbounded = -1;

// One block's pattern table: rows x width int64 offsets, row-major. width = k_b - 1.
class PatternTable {
 public:
  PatternTable() = default;
  // Takes the rows as given (no sorting). Use Topology::from_patterns to sort/deduplicate.
  PatternTable(int width, std::vector<std::int64_t> data);

  int width() const noexcept { return width_; }
  int block_size() const noexcept { return width_ + 1; }
  std::int64_t rows() const noexcept { return rows_; }
  const std::int64_t* row(std::int64_t p) const noexcept { return data_.data() + p * width_; }
  // Last offset of row p (0 for a 1-site block).
  std::int64_t span(std::int64_t p) const noexcept { return spans_[static_cast<std::size_t>(p)]; }
  const std::vector<std::int64_t>& data() const noexcept { return data_; }
  const std::vector<std::int64_t>& spans() const noexcept { return spans_; }

 private:
  int width_ = 0;
  std::int64_t rows_ = 0;
  std::vector<std::int64_t> data_;
  std::vector<std::int64_t> spans_;
};

struct GapSpec {
  std::int64_t gap_min = 1;
  std::int64_t gap_max = kUnbounded;  // kUnbounded (-1) = no upper bound
  bool bounded() const noexcept { return gap_max != kUnbounded; }
};

// Rank layout for a given (L, c): the mixed radices and the rank-space size.
struct RankLayout {
  std::int64_t L = 0;
  std::int64_t c = 1;
  int k = 0;
  int n_blocks = 0;
  std::uint64_t nq = 1;                 // c^k
  std::uint64_t P[kMaxBlocks] = {1, 1, 1};
  std::uint64_t G[kMaxBlocks] = {0, 0, 0};  // G[0] unused (anchor radix is L)
  std::uint64_t total = 0;              // full rank-space size (< 2^63)
  std::uint64_t per_anchor = 0;         // total / L: ranks sharing one a_1 digit
};

// An in-bounds placement of all sites (channel combo not yet chosen).
// rank = base * nq + q.
struct Placement {
  std::uint64_t base = 0;
  std::int64_t loci[kMaxK] = {0, 0, 0, 0, 0, 0};
};

class Topology {
 public:
  // Validates exactly like reference.Topology.__post_init__ (rows must already be unique
  // and sorted; offsets strictly increasing and positive; 1..3 blocks; one gap per block
  // boundary with 1 <= gap_min <= gap_max; total k in [2, 6]). Throws std::invalid_argument.
  Topology(std::vector<PatternTable> patterns, std::vector<GapSpec> gaps);

  // Builders (reference.window / split / dilated / from_patterns).
  static Topology window(int k, std::int64_t W, std::optional<std::int64_t> g_max = std::nullopt,
                         std::int64_t max_rows = kDefaultMaxPatternRows);
  static Topology split(const std::vector<int>& blocks, std::int64_t inner_w,
                        std::optional<std::int64_t> inner_g_max, std::int64_t gap_min,
                        std::optional<std::int64_t> gap_max,
                        std::int64_t max_rows = kDefaultMaxPatternRows);
  static Topology dilated(int k, std::int64_t W_local, std::int64_t stride, std::int64_t W_far,
                          std::int64_t max_rows = kDefaultMaxPatternRows);
  // Rows of each table may be in any order and contain duplicates: they are deduplicated
  // and sorted lexicographically, then the row limit is checked.
  static Topology from_patterns(std::vector<PatternTable> patterns, std::vector<GapSpec> gaps,
                                std::int64_t max_rows = kDefaultMaxPatternRows);

  int k() const noexcept { return k_; }
  int n_blocks() const noexcept { return static_cast<int>(pats_.size()); }
  int block_size(int b) const { return pats_.at(static_cast<std::size_t>(b)).block_size(); }
  const PatternTable& patterns(int b) const { return pats_.at(static_cast<std::size_t>(b)); }
  // Gap constraint in front of block b (b >= 1).
  const GapSpec& gap(int b) const { return gaps_.at(static_cast<std::size_t>(b - 1)); }
  const std::vector<GapSpec>& gaps() const noexcept { return gaps_; }

  // G_b for block b >= 1.
  std::uint64_t gap_radix(int b, std::int64_t L) const;
  // Mixed radices, most significant first: L, P_1, G_2, P_2, ..., c^k. No overflow check
  // on the product (c^k itself must fit; throws std::overflow_error otherwise).
  std::vector<std::uint64_t> radices(std::int64_t L, std::int64_t c) const;
  // Product of the radices; throws std::overflow_error if >= 2^63.
  std::uint64_t rank_space_size(std::int64_t L, std::int64_t c) const;
  RankLayout layout(std::int64_t L, std::int64_t c) const;

  // Exact number of in-bounds candidates (placement DP, as reference.count).
  unsigned __int128 count(std::int64_t L, std::int64_t c) const;

  // rank -> loci / columns. Returns false for a hole. Throws std::invalid_argument when
  // rank is outside [0, rank_space_size).
  bool decode(std::uint64_t rank, std::int64_t L, std::int64_t c, std::int64_t* loci,
              std::int64_t* cols) const;
  // Same with a precomputed layout (no allocation, no overflow re-check).
  bool decode(const RankLayout& lay, std::uint64_t rank, std::int64_t* loci,
              std::int64_t* cols) const;

  // Calls f(const Placement&) for every in-bounds placement whose first anchor is a1, in
  // ascending rank order. No divisions; used by the scan.
  template <class F>
  void for_each_placement(const RankLayout& lay, std::int64_t a1, F&& f) const {
    if (a1 < 0 || a1 >= lay.L) return;
    Placement pl;
    enum_block<0>(lay, a1, 0, -1, 0, pl, f);
  }

 private:
  template <int b, class F>
  void enum_block(const RankLayout& lay, std::int64_t a1, std::uint64_t prefix,
                  std::int64_t last, int pos, Placement& pl, F& f) const {
    const PatternTable& P = pats_[static_cast<std::size_t>(b)];
    const int kb = P.block_size();
    const int w = P.width();
    const bool is_last = (b + 1 == n_blocks());
    const std::int64_t L = lay.L;
    std::int64_t g_count, a0;
    if constexpr (b == 0) {
      g_count = 1;
      a0 = a1;
    } else {
      g_count = static_cast<std::int64_t>(lay.G[b]);
      a0 = last + gaps_[static_cast<std::size_t>(b - 1)].gap_min;
    }
    for (std::int64_t g = 0; g < g_count; ++g) {
      const std::int64_t a = a0 + g;
      if (a >= L) break;
      std::uint64_t base_a;
      if constexpr (b == 0) base_a = static_cast<std::uint64_t>(a1);
      else base_a = prefix * lay.G[b] + static_cast<std::uint64_t>(g);
      const std::int64_t nrows = P.rows();
      for (std::int64_t p = 0; p < nrows; ++p) {
        const std::int64_t end = a + P.span(p);
        if (end >= L) continue;
        const std::uint64_t base_p = base_a * lay.P[b] + static_cast<std::uint64_t>(p);
        pl.loci[pos] = a;
        const std::int64_t* row = P.row(p);
        for (int j = 0; j < w; ++j) pl.loci[pos + 1 + j] = a + row[j];
        if (is_last) {
          pl.base = base_p;
          f(static_cast<const Placement&>(pl));
        } else if constexpr (b + 1 < kMaxBlocks) {
          enum_block<b + 1>(lay, a1, base_p, end, pos + kb, pl, f);
        }
      }
    }
  }

  std::vector<PatternTable> pats_;
  std::vector<GapSpec> gaps_;
  int k_ = 0;
};

}  // namespace hgsse
