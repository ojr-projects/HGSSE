// Packed column store for binary sample-by-column data (spec §3.2).
//
// Layout
//   * uint64 words, logically shape (n_cols, W64), column-major by column: the words of
//     one column are contiguous, column j starts at data() + j * W64.
//   * W64 = ceil(M / 64) rounded up to a multiple of 8, so every column is a whole number
//     of 64-byte cache lines and every column start is 64-byte aligned.
//   * Bit (m % 64) of word (m / 64) holds sample m.
//   * INVARIANT: every bit belonging to a sample index >= M is zero ("padding bits").
//     Counting code relies on this: popcount over AND-monomials of whole columns is exact
//     without masking, because AND of zeros is zero (spec D4). Never write complements.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace hgsse {

class BitMatrix {
 public:
  static constexpr std::size_t kAlignBytes = 64;
  static constexpr std::size_t kWordAlign = kAlignBytes / sizeof(std::uint64_t);  // 8

  // Number of words per column for M samples.
  static constexpr std::size_t words_for(std::size_t M) noexcept {
    const std::size_t w = (M + 63) / 64;
    return (w + kWordAlign - 1) / kWordAlign * kWordAlign;
  }

  BitMatrix() = default;
  // All-zero matrix of M samples by n_cols columns.
  BitMatrix(std::size_t M, std::size_t n_cols);

  BitMatrix(BitMatrix&&) noexcept = default;
  BitMatrix& operator=(BitMatrix&&) noexcept = default;
  BitMatrix(const BitMatrix&) = delete;
  BitMatrix& operator=(const BitMatrix&) = delete;

  // Pack a dense 0/1 byte matrix. Element (m, j) is read from
  //   src[m * row_stride + j * col_stride]   (strides in elements, any layout; C order is
  //   row_stride = n_cols, col_stride = 1).
  // Throws std::invalid_argument if any element is not 0 or 1.
  static BitMatrix pack(const std::uint8_t* src, std::size_t M, std::size_t n_cols,
                        std::ptrdiff_t row_stride, std::ptrdiff_t col_stride);

  // Unpack into a dense C-order (M, n_cols) 0/1 byte buffer of size M * n_cols.
  void unpack(std::uint8_t* dst) const;

  std::size_t M() const noexcept { return M_; }
  std::size_t n_cols() const noexcept { return n_cols_; }
  std::size_t W64() const noexcept { return W64_; }
  // Number of 64-bit words that actually contain samples: ceil(M / 64) <= W64.
  std::size_t used_words() const noexcept { return (M_ + 63) / 64; }
  std::size_t size_words() const noexcept { return n_cols_ * W64_; }

  std::uint64_t* data() noexcept { return words_.get(); }
  const std::uint64_t* data() const noexcept { return words_.get(); }
  std::uint64_t* col(std::size_t j) noexcept { return words_.get() + j * W64_; }
  const std::uint64_t* col(std::size_t j) const noexcept { return words_.get() + j * W64_; }

  bool get(std::size_t m, std::size_t j) const noexcept {
    return (col(j)[m >> 6] >> (m & 63)) & 1u;
  }
  // Only for m < M (keeps the padding invariant).
  void set(std::size_t m, std::size_t j, bool v) noexcept {
    const std::uint64_t bit = std::uint64_t{1} << (m & 63);
    if (v) col(j)[m >> 6] |= bit; else col(j)[m >> 6] &= ~bit;
  }

  // Number of ones in column j.
  std::uint64_t popcount(std::size_t j) const noexcept;

  // True iff every padding bit (sample index >= M, in every column) is zero.
  bool padding_is_zero() const noexcept;

 private:
  struct AlignedFree {
    void operator()(std::uint64_t* p) const noexcept;
  };

  std::size_t M_ = 0;
  std::size_t n_cols_ = 0;
  std::size_t W64_ = 0;
  std::unique_ptr<std::uint64_t[], AlignedFree> words_;
};

}  // namespace hgsse
