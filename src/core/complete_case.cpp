#include "core/complete_case.hpp"

#include <bit>
#include <stdexcept>

#include "core/counts.hpp"

namespace hgsse {

void validate_presence(const BitMatrix& bits, const BitMatrix& presence, std::int64_t c) {
  if (c < 1) throw std::invalid_argument("c must be >= 1");
  if (presence.n_cols() * static_cast<std::size_t>(c) != bits.n_cols())
    throw std::invalid_argument("presence must have one column per locus (n_cols / c)");
  if (presence.M() != bits.M())
    throw std::invalid_argument("presence and value bits must have the same number of samples");
  if (!presence.padding_is_zero())
    throw std::invalid_argument("presence padding bits must be zero");
  const std::size_t nw = bits.used_words();
  for (std::size_t l = 0; l < presence.n_cols(); ++l) {
    const std::uint64_t* p = presence.col(l);
    for (std::int64_t ch = 0; ch < c; ++ch) {
      const std::uint64_t* v = bits.col(l * static_cast<std::size_t>(c) + static_cast<std::size_t>(ch));
      for (std::size_t w = 0; w < nw; ++w)
        if (v[w] & ~p[w])
          throw std::invalid_argument("value bits must be 0 where the sample is missing "
                                      "(value column not a subset of its presence column)");
    }
  }
}

void and_monomials_cc(const std::uint64_t* const* v, const std::uint64_t* const* p, int k,
                      std::size_t w0, std::size_t w1, std::int64_t* n) {
  for (int T = 0; T < (1 << k); ++T) {
    std::uint64_t s = 0;
    for (std::size_t w = w0; w < w1; ++w) {
      std::uint64_t acc = ~std::uint64_t{0};
      for (int j = 0; j < k; ++j) acc &= (T >> j & 1) ? v[j][w] : p[j][w];
      s += static_cast<std::uint64_t>(std::popcount(acc));
    }
    n[T] = static_cast<std::int64_t>(s);
  }
}

namespace {
void cc_ptrs(const BitMatrix& bits, const BitMatrix& presence, std::int64_t c,
             const std::int64_t* cols, int k, const std::uint64_t** v, const std::uint64_t** p) {
  for (int j = 0; j < k; ++j) {
    if (cols[j] < 0 || static_cast<std::size_t>(cols[j]) >= bits.n_cols())
      throw std::out_of_range("column index out of range");
    v[j] = bits.col(static_cast<std::size_t>(cols[j]));
    p[j] = presence.col(static_cast<std::size_t>(cols[j] / c));
  }
}
}  // namespace

void cell_table_cc(const BitMatrix& bits, const BitMatrix& presence, std::int64_t c,
                   const std::int64_t* cols, int k, std::int64_t* cells) {
  const std::uint64_t* v[16];
  const std::uint64_t* p[16];
  cc_ptrs(bits, presence, c, cols, k, v, p);
  and_monomials_cc(v, p, k, 0, bits.used_words(), cells);
  mobius_superset(cells, k);
}

void cell_tables_stratified_cc(const BitMatrix& bits, const BitMatrix& presence,
                               std::int64_t c, const SampleStrata& st,
                               const std::int64_t* cols, int k, std::int64_t* cells,
                               bool all_strata) {
  const int size = 1 << k;
  const std::uint64_t* v[16];
  const std::uint64_t* p[16];
  cc_ptrs(bits, presence, c, cols, k, v, p);
  for (int h = 0; h < st.n_strata(); ++h) {
    std::int64_t* row = cells + static_cast<std::size_t>(h) * static_cast<std::size_t>(size);
    if (!all_strata && !st.active(h)) {
      for (int x = 0; x < size; ++x) row[x] = 0;
      continue;
    }
    const std::size_t w0 = static_cast<std::size_t>(st.word_off[h]);
    and_monomials_cc(v, p, k, w0, w0 + static_cast<std::size_t>(st.n_words[h]), row);
    mobius_superset(row, k);
  }
}

bool table_informative(const std::int64_t* cells, int k, std::int64_t min_size) noexcept {
  std::int64_t n = 0;
  bool zp = false, zm = false;
  for (int x = 0; x < (1 << k); ++x) {
    n += cells[x];
    if (cells[x] == 0) {
      if (((k - std::popcount(static_cast<unsigned>(x))) & 1) == 0) zp = true;
      else zm = true;
    }
  }
  if (n <= 0 || n < min_size) return false;
  return !(zp && zm);
}

Score cc_score(const std::int64_t* cells, int k, std::int64_t min_complete, bool* informative) {
  const bool inf = table_informative(cells, k, min_complete);
  if (informative) *informative = inf;
  if (!inf) return Score{};
  const G2Result r = g2(cells, k);
  return Score{r.g2, r.z};
}

}  // namespace hgsse
