#include "core/topology.hpp"

#include <algorithm>
#include <functional>
#include <set>

namespace hgsse {

namespace {

void limit_check(std::int64_t n, std::int64_t max_rows) {
  if (n > max_rows)
    throw std::invalid_argument("pattern table exceeds " + std::to_string(max_rows) + " rows");
}

std::vector<std::int64_t> compute_spans(int width, std::int64_t rows,
                                        const std::vector<std::int64_t>& data) {
  std::vector<std::int64_t> s(static_cast<std::size_t>(rows), 0);
  if (width > 0)
    for (std::int64_t p = 0; p < rows; ++p)
      s[static_cast<std::size_t>(p)] = data[static_cast<std::size_t>(p * width + width - 1)];
  return s;
}

// reference._window_rows: all offset tuples o_1 < ... < o_m with o_m <= W and every gap
// (anchor -> o_1 included) <= g_max, generated in lexicographic order.
PatternTable window_rows(int kb, std::int64_t W, std::optional<std::int64_t> g_max,
                         std::int64_t max_rows) {
  if (kb < 1 || kb > kMaxK)
    throw std::invalid_argument("total order k must be in [2, 6]");
  const int m = kb - 1;
  if (m == 0) return PatternTable(0, {});
  const std::int64_t gm = g_max ? *g_max : W;
  std::vector<std::int64_t> data;
  std::int64_t nrows = 0;
  std::int64_t cur[kMaxK];
  std::function<void(std::int64_t, int)> rec = [&](std::int64_t prev, int depth) {
    const int remaining = m - depth;
    const std::int64_t hi = std::min(prev + gm, W - remaining + 1);
    for (std::int64_t o = prev + 1; o <= hi; ++o) {
      cur[depth] = o;
      if (remaining == 1) {
        data.insert(data.end(), cur, cur + m);
        ++nrows;
        limit_check(nrows, max_rows);
      } else {
        rec(o, depth + 1);
      }
    }
  };
  rec(0, 0);
  if (nrows == 0) throw std::invalid_argument("window admits no patterns");
  return PatternTable(m, std::move(data));
}

}  // namespace

// ---------------------------------------------------------------------------
// PatternTable
// ---------------------------------------------------------------------------
PatternTable::PatternTable(int width, std::vector<std::int64_t> data)
    : width_(width), data_(std::move(data)) {
  if (width < 0) throw std::invalid_argument("pattern width must be >= 0");
  if (width == 0) {
    // A 1-site block: exactly one (empty) row unless explicitly given rows = 0 via data.
    rows_ = 1;
    data_.clear();
  } else {
    if (data_.size() % static_cast<std::size_t>(width) != 0)
      throw std::invalid_argument("pattern data length is not a multiple of the width");
    rows_ = static_cast<std::int64_t>(data_.size() / static_cast<std::size_t>(width));
  }
  spans_ = compute_spans(width_, rows_, data_);
}

// ---------------------------------------------------------------------------
// Topology
// ---------------------------------------------------------------------------
Topology::Topology(std::vector<PatternTable> patterns, std::vector<GapSpec> gaps)
    : pats_(std::move(patterns)), gaps_(std::move(gaps)) {
  for (const PatternTable& P : pats_) {
    if (P.rows() == 0) throw std::invalid_argument("empty pattern table");
    const int w = P.width();
    if (w > 0) {
      for (std::int64_t p = 0; p < P.rows(); ++p) {
        const std::int64_t* r = P.row(p);
        if (r[0] < 1) throw std::invalid_argument("offsets must be strictly increasing and positive");
        for (int j = 1; j < w; ++j)
          if (r[j] - r[j - 1] < 1)
            throw std::invalid_argument("offsets must be strictly increasing and positive");
      }
      for (std::int64_t p = 1; p < P.rows(); ++p) {
        const std::int64_t* a = P.row(p - 1);
        const std::int64_t* b = P.row(p);
        if (!std::lexicographical_compare(a, a + w, b, b + w))
          throw std::invalid_argument("pattern rows must be unique and in lexicographic order");
      }
    }
  }
  const int B = static_cast<int>(pats_.size());
  if (B < 1 || B > kMaxBlocks) throw std::invalid_argument("1..3 blocks");
  if (static_cast<int>(gaps_.size()) != B - 1)
    throw std::invalid_argument("need one (gap_min, gap_max) per block boundary");
  for (const GapSpec& g : gaps_) {
    if (g.gap_max < kUnbounded) throw std::invalid_argument("need 1 <= gap_min <= gap_max");
    if (g.gap_min < 1 || (g.bounded() && g.gap_max < g.gap_min))
      throw std::invalid_argument("need 1 <= gap_min <= gap_max");
  }
  k_ = 0;
  for (const PatternTable& P : pats_) k_ += P.block_size();
  if (k_ < 2 || k_ > kMaxK) throw std::invalid_argument("total order k must be in [2, 6]");
}

Topology Topology::window(int k, std::int64_t W, std::optional<std::int64_t> g_max,
                          std::int64_t max_rows) {
  std::vector<PatternTable> pats;
  pats.push_back(window_rows(k, W, g_max, max_rows));
  return Topology(std::move(pats), {});
}

Topology Topology::split(const std::vector<int>& blocks, std::int64_t inner_w,
                         std::optional<std::int64_t> inner_g_max, std::int64_t gap_min,
                         std::optional<std::int64_t> gap_max, std::int64_t max_rows) {
  if (blocks.empty() || blocks.size() > static_cast<std::size_t>(kMaxBlocks))
    throw std::invalid_argument("1..3 blocks");
  std::vector<PatternTable> pats;
  for (int kb : blocks) pats.push_back(window_rows(kb, inner_w, inner_g_max, max_rows));
  if (gap_max && *gap_max < 0) throw std::invalid_argument("need 1 <= gap_min <= gap_max");
  std::vector<GapSpec> gaps(blocks.size() - 1, GapSpec{gap_min, gap_max ? *gap_max : kUnbounded});
  return Topology(std::move(pats), std::move(gaps));
}

Topology Topology::dilated(int k, std::int64_t W_local, std::int64_t stride, std::int64_t W_far,
                           std::int64_t max_rows) {
  if (k < 1 || k > kMaxK) throw std::invalid_argument("total order k must be in [2, 6]");
  if (stride == 0) throw std::invalid_argument("stride must be non-zero");
  std::set<std::int64_t> S;
  for (std::int64_t o = 1; o <= W_local; ++o) S.insert(o);
  if (stride > 0)
    for (std::int64_t o = stride; o <= W_far; o += stride) S.insert(o);
  const std::vector<std::int64_t> v(S.begin(), S.end());
  const int m = k - 1;
  const std::int64_t n = static_cast<std::int64_t>(v.size());
  // comb(n, m) with saturation
  {
    long double comb = 1.0L;
    if (m > n) comb = 0.0L;
    else
      for (int i = 0; i < m; ++i) comb = comb * static_cast<long double>(n - i) / (i + 1);
    if (comb > static_cast<long double>(max_rows) + 0.5L)
      throw std::invalid_argument("pattern table exceeds " + std::to_string(max_rows) + " rows");
  }
  if (m == 0) {
    std::vector<PatternTable> pats{PatternTable(0, {})};
    return Topology(std::move(pats), {});
  }
  if (m > n) throw std::invalid_argument("dilated admits no patterns");
  std::vector<std::int64_t> data;
  std::vector<int> idx(static_cast<std::size_t>(m));
  for (int i = 0; i < m; ++i) idx[static_cast<std::size_t>(i)] = i;
  while (true) {
    for (int i = 0; i < m; ++i) data.push_back(v[static_cast<std::size_t>(idx[static_cast<std::size_t>(i)])]);
    int i = m - 1;
    while (i >= 0 && idx[static_cast<std::size_t>(i)] == n - m + i) --i;
    if (i < 0) break;
    ++idx[static_cast<std::size_t>(i)];
    for (int j = i + 1; j < m; ++j) idx[static_cast<std::size_t>(j)] = idx[static_cast<std::size_t>(j - 1)] + 1;
  }
  std::vector<PatternTable> pats{PatternTable(m, std::move(data))};
  return Topology(std::move(pats), {});
}

Topology Topology::from_patterns(std::vector<PatternTable> patterns, std::vector<GapSpec> gaps,
                                 std::int64_t max_rows) {
  std::vector<PatternTable> out;
  for (const PatternTable& P : patterns) {
    if (P.rows() == 0) throw std::invalid_argument("empty pattern table");
    const int w = P.width();
    if (w == 0) {
      out.emplace_back(0, std::vector<std::int64_t>{});
      continue;
    }
    std::vector<std::vector<std::int64_t>> rows;
    rows.reserve(static_cast<std::size_t>(P.rows()));
    for (std::int64_t p = 0; p < P.rows(); ++p) rows.emplace_back(P.row(p), P.row(p) + w);
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    limit_check(static_cast<std::int64_t>(rows.size()), max_rows);
    std::vector<std::int64_t> data;
    data.reserve(rows.size() * static_cast<std::size_t>(w));
    for (const auto& r : rows) data.insert(data.end(), r.begin(), r.end());
    out.emplace_back(w, std::move(data));
  }
  return Topology(std::move(out), std::move(gaps));
}

// ---------------------------------------------------------------------------
// Rank space
// ---------------------------------------------------------------------------
std::uint64_t Topology::gap_radix(int b, std::int64_t L) const {
  const GapSpec& g = gap(b);
  const std::int64_t top = g.bounded() ? std::min(g.gap_max, L - 1) : L - 1;
  const std::int64_t n = top - g.gap_min + 1;
  return n > 0 ? static_cast<std::uint64_t>(n) : 0;
}

std::vector<std::uint64_t> Topology::radices(std::int64_t L, std::int64_t c) const {
  if (L < 0) throw std::invalid_argument("L must be >= 0");
  if (c < 1) throw std::invalid_argument("c must be >= 1");
  std::vector<std::uint64_t> r;
  r.push_back(static_cast<std::uint64_t>(L));
  r.push_back(static_cast<std::uint64_t>(pats_[0].rows()));
  for (int b = 1; b < n_blocks(); ++b) {
    r.push_back(gap_radix(b, L));
    r.push_back(static_cast<std::uint64_t>(pats_[static_cast<std::size_t>(b)].rows()));
  }
  unsigned __int128 nq = 1;
  for (int j = 0; j < k_; ++j) {
    nq *= static_cast<unsigned __int128>(c);
    if (nq >= (static_cast<unsigned __int128>(1) << 63))
      throw std::overflow_error("rank space does not fit in a signed 64-bit integer");
  }
  r.push_back(static_cast<std::uint64_t>(nq));
  return r;
}

std::uint64_t Topology::rank_space_size(std::int64_t L, std::int64_t c) const {
  const auto r = radices(L, c);
  for (std::uint64_t x : r)
    if (x == 0) return 0;
  unsigned __int128 n = 1;
  const unsigned __int128 lim = static_cast<unsigned __int128>(1) << 63;
  for (std::uint64_t x : r) {
    n *= x;
    if (n >= lim) throw std::overflow_error("rank space does not fit in a signed 64-bit integer");
  }
  return static_cast<std::uint64_t>(n);
}

RankLayout Topology::layout(std::int64_t L, std::int64_t c) const {
  RankLayout lay;
  lay.L = L;
  lay.c = c;
  lay.k = k_;
  lay.n_blocks = n_blocks();
  lay.total = rank_space_size(L, c);  // validates L, c, overflow
  const auto r = radices(L, c);
  lay.P[0] = r[1];
  for (int b = 1; b < n_blocks(); ++b) {
    lay.G[b] = r[static_cast<std::size_t>(2 * b)];
    lay.P[b] = r[static_cast<std::size_t>(2 * b + 1)];
  }
  lay.nq = r.back();
  lay.per_anchor = L > 0 ? lay.total / static_cast<std::uint64_t>(L) : 0;
  return lay;
}

unsigned __int128 Topology::count(std::int64_t L, std::int64_t c) const {
  if (c < 1) throw std::invalid_argument("c must be >= 1");
  if (L <= 0) return 0;
  using u128 = unsigned __int128;
  u128 nq = 1;
  for (int j = 0; j < k_; ++j) nq *= static_cast<u128>(c);
  const std::size_t n = static_cast<std::size_t>(L);

  auto span_hist = [&](int b) {
    std::vector<std::pair<std::int64_t, u128>> h;  // (span, multiplicity), span < L
    std::vector<std::int64_t> sp = pats_[static_cast<std::size_t>(b)].spans();
    std::sort(sp.begin(), sp.end());
    for (std::int64_t s : sp) {
      if (s >= L) break;
      if (!h.empty() && h.back().first == s) h.back().second += 1;
      else h.emplace_back(s, 1);
    }
    return h;
  };

  // N[e] = number of placements of blocks 0..b whose last site is e.
  std::vector<u128> N(n, 0);
  for (const auto& [s, m] : span_hist(0)) N[static_cast<std::size_t>(s)] += m;
  for (std::size_t e = 1; e < n; ++e) N[e] += N[e - 1];

  std::vector<u128> cs(n + 1), S(n), Nn(n);
  for (int b = 1; b < n_blocks(); ++b) {
    const GapSpec& g = gap(b);
    const std::int64_t gmax_eff = g.bounded() ? g.gap_max : L;
    cs[0] = 0;
    for (std::size_t i = 0; i < n; ++i) cs[i + 1] = cs[i] + N[i];
    for (std::int64_t a = 0; a < L; ++a) {
      const std::int64_t hi = std::clamp<std::int64_t>(a - g.gap_min + 1, 0, L);
      // a - gmax_eff may underflow for huge gmax: clamp carefully.
      std::int64_t lo = (gmax_eff > a) ? 0 : std::clamp<std::int64_t>(a - gmax_eff, 0, L);
      lo = std::min(lo, hi);
      S[static_cast<std::size_t>(a)] = cs[static_cast<std::size_t>(hi)] - cs[static_cast<std::size_t>(lo)];
    }
    std::fill(Nn.begin(), Nn.end(), 0);
    for (const auto& [s, m] : span_hist(b))
      for (std::int64_t e = s; e < L; ++e)
        Nn[static_cast<std::size_t>(e)] += m * S[static_cast<std::size_t>(e - s)];
    N.swap(Nn);
  }
  u128 tot = 0;
  for (u128 x : N) tot += x;
  return tot * nq;
}

bool Topology::decode(std::uint64_t rank, std::int64_t L, std::int64_t c, std::int64_t* loci,
                      std::int64_t* cols) const {
  const RankLayout lay = layout(L, c);
  return decode(lay, rank, loci, cols);
}

bool Topology::decode(const RankLayout& lay, std::uint64_t rank, std::int64_t* loci,
                      std::int64_t* cols) const {
  if (rank >= lay.total) throw std::invalid_argument("rank out of range");
  const int B = lay.n_blocks;
  std::uint64_t r = rank;
  const std::uint64_t q = r % lay.nq;
  r /= lay.nq;
  std::uint64_t pdig[kMaxBlocks] = {0, 0, 0}, gdig[kMaxBlocks] = {0, 0, 0};
  for (int b = B - 1; b >= 1; --b) {
    pdig[b] = r % lay.P[b];
    r /= lay.P[b];
    gdig[b] = r % lay.G[b];
    r /= lay.G[b];
  }
  pdig[0] = r % lay.P[0];
  r /= lay.P[0];
  const std::int64_t a1 = static_cast<std::int64_t>(r);  // < L since rank < total
  std::int64_t last = -1, a = a1;
  int pos = 0;
  for (int b = 0; b < B; ++b) {
    const PatternTable& P = pats_[static_cast<std::size_t>(b)];
    if (b > 0) a = last + gaps_[static_cast<std::size_t>(b - 1)].gap_min + static_cast<std::int64_t>(gdig[b]);
    const std::int64_t p = static_cast<std::int64_t>(pdig[b]);
    const std::int64_t end = a + P.span(p);
    if (end >= lay.L) return false;
    loci[pos] = a;
    const std::int64_t* row = P.row(p);
    for (int j = 0; j < P.width(); ++j) loci[pos + 1 + j] = a + row[j];
    pos += P.block_size();
    last = end;
  }
  if (cols) {
    const std::uint64_t c = static_cast<std::uint64_t>(lay.c);
    std::uint64_t qq = q;
    for (int j = k_ - 1; j >= 0; --j) {
      cols[j] = loci[j] * lay.c + static_cast<std::int64_t>(qq % c);
      qq /= c;
    }
  }
  return true;
}

}  // namespace hgsse
