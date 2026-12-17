// nanobind module hgsse._core.
//
// Layout: one static bind_<area>(nb::module_&) function per C++ area, all called from
// NB_MODULE at the bottom. Add new areas (topology, stats, scan) as further bind_*
// functions in this file and register them there. Conventions:
//   * Heavy C++ calls release the GIL (nb::gil_scoped_release) after argument conversion.
//   * Arrays returned as views use rv_policy::reference_internal so the view keeps its
//     owner alive; freshly computed arrays are owned by a capsule (see owned_array()).
//   * std::invalid_argument -> ValueError, std::out_of_range -> IndexError (nanobind default).

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <omp.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "core/bitmatrix.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using hgsse::BitMatrix;

// Wrap a new[]-allocated buffer in a numpy array that owns (and eventually delete[]s) it.
template <typename T>
nb::ndarray<nb::numpy, T> owned_array(T* data, std::initializer_list<std::size_t> shape) {
  nb::capsule owner(data, [](void* p) noexcept { delete[] static_cast<T*>(p); });
  return nb::ndarray<nb::numpy, T>(data, shape, owner);
}

// ---------------------------------------------------------------------------
// BitMatrix
// ---------------------------------------------------------------------------
using U8Matrix = nb::ndarray<const std::uint8_t, nb::ndim<2>, nb::device::cpu>;

void bind_bitmatrix(nb::module_& m) {
  nb::class_<BitMatrix>(m, "BitMatrix",
      "Packed 0/1 column store (spec 3.2): uint64 words of shape (n_cols, W64), each\n"
      "column contiguous and 64-byte aligned, bit m%64 of word m//64 is sample m,\n"
      "all padding bits zero.")
      .def("__init__",
           [](BitMatrix* self, U8Matrix a) {
             const std::size_t M = a.shape(0), n_cols = a.shape(1);
             const std::uint8_t* src = a.data();
             const std::ptrdiff_t rs = a.stride(0), cs = a.stride(1);
             nb::gil_scoped_release release;
             new (self) BitMatrix(BitMatrix::pack(src, M, n_cols, rs, cs));
           },
           nb::arg("dense").noconvert(),  // no silent dtype casts (256 -> 0)
           "Pack a (M, n_cols) uint8 array of 0/1 values (any strides).")
      .def_prop_ro("M", &BitMatrix::M, "Number of samples.")
      .def_prop_ro("n_cols", &BitMatrix::n_cols, "Number of columns.")
      .def_prop_ro("W64", &BitMatrix::W64, "Words per column (multiple of 8).")
      .def_prop_ro(
          "words",
          [](BitMatrix& bm) {
            return nb::ndarray<nb::numpy, const std::uint64_t, nb::ndim<2>>(
                bm.data(), {bm.n_cols(), bm.W64()}, nb::handle());
          },
          nb::rv_policy::reference_internal,
          "Zero-copy read-only uint64 view of shape (n_cols, W64).")
      .def(
          "unpack",
          [](const BitMatrix& bm) {
            auto* out = new std::uint8_t[bm.M() * bm.n_cols() + 1];
            {
              nb::gil_scoped_release release;
              bm.unpack(out);
            }
            return owned_array<std::uint8_t>(out, {bm.M(), bm.n_cols()});
          },
          "Dense (M, n_cols) uint8 0/1 copy.")
      .def(
          "col_popcounts",
          [](const BitMatrix& bm) {
            auto* out = new std::uint64_t[bm.n_cols() + 1];
            for (std::size_t j = 0; j < bm.n_cols(); ++j) out[j] = bm.popcount(j);
            return owned_array<std::uint64_t>(out, {bm.n_cols()});
          },
          "Number of ones per column, uint64 array of shape (n_cols,).")
      .def("padding_is_zero", &BitMatrix::padding_is_zero,
           "True iff all bits for sample indices >= M are zero.")
      .def("__repr__", [](const BitMatrix& bm) {
        return "BitMatrix(M=" + std::to_string(bm.M()) + ", n_cols=" +
               std::to_string(bm.n_cols()) + ", W64=" + std::to_string(bm.W64()) + ")";
      });
}

// ---------------------------------------------------------------------------
// Build / runtime information
// ---------------------------------------------------------------------------
void bind_info(nb::module_& m) {
  m.def("has_cuda", []() { return static_cast<bool>(HGSSE_HAS_CUDA); },
        "True if the CUDA backend was compiled in.");
  m.def("omp_max_threads", []() { return omp_get_max_threads(); },
        "OpenMP's default maximum thread count.");
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "HGSSE C++ core (bit-packed storage, topology, statistics, scan).";
  bind_info(m);
  bind_bitmatrix(m);
  // bind_topology(m);   // M1
  // bind_stats(m);      // M1
  // bind_scan(m);       // M1 (CPU), M2 (CUDA)
}
