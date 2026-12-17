#include "core/bitmatrix.hpp"

#include <bit>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>

namespace hgsse {

void BitMatrix::AlignedFree::operator()(std::uint64_t* p) const noexcept { std::free(p); }

BitMatrix::BitMatrix(std::size_t M, std::size_t n_cols)
    : M_(M), n_cols_(n_cols), W64_(words_for(M)) {
  // aligned_alloc requires size to be a multiple of the alignment; W64 is a multiple of 8
  // words = 64 bytes. Always allocate at least one cache line so data() is never null.
  std::size_t bytes = n_cols_ * W64_ * sizeof(std::uint64_t);
  if (bytes == 0) bytes = kAlignBytes;
  void* p = std::aligned_alloc(kAlignBytes, bytes);
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  words_.reset(static_cast<std::uint64_t*>(p));
}

BitMatrix BitMatrix::pack(const std::uint8_t* src, std::size_t M, std::size_t n_cols,
                          std::ptrdiff_t row_stride, std::ptrdiff_t col_stride) {
  BitMatrix bm(M, n_cols);
  const std::size_t full = M / 64;
  const std::size_t tail = M % 64;
  bool bad = false;

  // One column per iteration: each output word is assembled in a register from 64
  // consecutive samples, so threads never share output words.
#pragma omp parallel for schedule(static) reduction(|| : bad) if (n_cols * M > (1u << 20))
  for (std::ptrdiff_t jj = 0; jj < static_cast<std::ptrdiff_t>(n_cols); ++jj) {
    const std::size_t j = static_cast<std::size_t>(jj);
    std::uint64_t* out = bm.col(j);
    const std::uint8_t* base = src + jj * col_stride;
    std::uint8_t acc_or = 0;
    for (std::size_t w = 0; w <= full; ++w) {
      const std::size_t n = (w < full) ? 64 : tail;
      if (n == 0) break;
      std::uint64_t word = 0;
      const std::uint8_t* p = base + static_cast<std::ptrdiff_t>(w * 64) * row_stride;
      for (std::size_t b = 0; b < n; ++b) {
        const std::uint8_t v = p[static_cast<std::ptrdiff_t>(b) * row_stride];
        acc_or |= v;
        word |= static_cast<std::uint64_t>(v & 1u) << b;
      }
      out[w] = word;
    }
    if (acc_or > 1) bad = true;
  }
  if (bad) throw std::invalid_argument("BitMatrix.pack: input values must be 0 or 1");
  return bm;
}

void BitMatrix::unpack(std::uint8_t* dst) const {
#pragma omp parallel for schedule(static) if (n_cols_ * M_ > (1u << 20))
  for (std::ptrdiff_t mm = 0; mm < static_cast<std::ptrdiff_t>(M_); ++mm) {
    const std::size_t m = static_cast<std::size_t>(mm);
    std::uint8_t* row = dst + m * n_cols_;
    const std::size_t w = m >> 6, b = m & 63;
    for (std::size_t j = 0; j < n_cols_; ++j) row[j] = (col(j)[w] >> b) & 1u;
  }
}

std::uint64_t BitMatrix::popcount(std::size_t j) const noexcept {
  const std::uint64_t* c = col(j);
  std::uint64_t n = 0;
  for (std::size_t w = 0; w < W64_; ++w) n += static_cast<std::uint64_t>(std::popcount(c[w]));
  return n;
}

bool BitMatrix::padding_is_zero() const noexcept {
  const std::size_t used = used_words();
  const std::size_t tail = M_ % 64;
  const std::uint64_t tail_mask = tail ? ~((std::uint64_t{1} << tail) - 1) : 0;
  for (std::size_t j = 0; j < n_cols_; ++j) {
    const std::uint64_t* c = col(j);
    if (tail && (c[used - 1] & tail_mask)) return false;
    for (std::size_t w = used; w < W64_; ++w)
      if (c[w]) return false;
  }
  return true;
}

}  // namespace hgsse
