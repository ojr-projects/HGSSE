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
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <omp.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

#include "core/bitmatrix.hpp"
#include "core/complete_case.hpp"
#include "core/counts.hpp"
#include "core/scan_cpu.hpp"
#include "core/stats.hpp"
#include "core/strata.hpp"
#include "core/tarone.hpp"
#include "core/topology.hpp"
#if HGSSE_HAS_CUDA
#include "cuda/scan_cuda.hpp"
#endif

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
// Shared helpers
// ---------------------------------------------------------------------------
using hgsse::Topology;
using I64Vec = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::device::cpu, nb::c_contig>;
using I64Mat = nb::ndarray<const std::int64_t, nb::ndim<2>, nb::device::cpu, nb::c_contig>;
using U8Vec = nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::device::cpu, nb::c_contig>;

nb::object py_int_u128(unsigned __int128 v) {
  char buf[64];
  int i = 63;
  buf[i] = '\0';
  if (v == 0) buf[--i] = '0';
  while (v > 0) {
    buf[--i] = static_cast<char>('0' + static_cast<int>(v % 10));
    v /= 10;
  }
  return nb::steal(PyLong_FromString(buf + i, nullptr, 10));
}

int table_k(const I64Vec& t) {
  const std::size_t n = t.shape(0);
  int k = 0;
  while ((std::size_t{1} << k) < n) ++k;
  if (n < 2 || (std::size_t{1} << k) != n || k > hgsse::kMaxK)
    throw std::invalid_argument("table length must be 2**k with 1 <= k <= 6");
  return k;
}

std::vector<std::int64_t> column_list(const BitMatrix& bm, const I64Vec& cols) {
  const std::size_t k = cols.shape(0);
  if (k < 1 || k > 16) throw std::invalid_argument("need 1..16 columns");
  std::vector<std::int64_t> v(cols.data(), cols.data() + k);
  for (std::int64_t c : v)
    if (c < 0 || static_cast<std::size_t>(c) >= bm.n_cols()) throw std::out_of_range("column index out of range");
  return v;
}

std::optional<std::int64_t> opt_i64(const nb::object& o) {
  if (o.is_none()) return std::nullopt;
  return nb::cast<std::int64_t>(o);
}

// ---------------------------------------------------------------------------
// Topology
// ---------------------------------------------------------------------------
void bind_topology(nb::module_& m) {
  m.attr("DEFAULT_MAX_PATTERN_ROWS") = hgsse::kDefaultMaxPatternRows;
  nb::class_<Topology>(m, "Topology",
      "Blocks of offset-pattern tables with outer gap constraints (spec 5). Built with the\n"
      "static builders window / split / dilated / from_patterns.")
      .def_static("window",
           [](int k, std::int64_t W, nb::object g_max, std::int64_t max_rows) {
             return Topology::window(k, W, opt_i64(g_max), max_rows);
           },
           "k"_a, "W"_a, "g_max"_a = nb::none(), "max_rows"_a = hgsse::kDefaultMaxPatternRows)
      .def_static("split",
           [](std::vector<int> blocks, std::int64_t inner_w, nb::object inner_g_max,
              std::int64_t gap_min, nb::object gap_max, std::int64_t max_rows) {
             return Topology::split(blocks, inner_w, opt_i64(inner_g_max), gap_min,
                                    opt_i64(gap_max), max_rows);
           },
           "blocks"_a, "inner_w"_a, "inner_g_max"_a = nb::none(), "gap_min"_a = 1,
           "gap_max"_a = nb::none(), "max_rows"_a = hgsse::kDefaultMaxPatternRows)
      .def_static("dilated", &Topology::dilated, "k"_a, "W_local"_a, "stride"_a, "W_far"_a,
                  "max_rows"_a = hgsse::kDefaultMaxPatternRows)
      .def_static("from_patterns",
           [](std::vector<I64Mat> pats, std::vector<std::pair<std::int64_t, nb::object>> gaps,
              std::int64_t max_rows) {
             std::vector<hgsse::PatternTable> tabs;
             for (const I64Mat& P : pats) {
               const std::size_t rows = P.shape(0), w = P.shape(1);
               if (rows == 0) throw std::invalid_argument("empty pattern table");
               std::vector<std::int64_t> d(P.data(), P.data() + rows * w);
               if (w == 0) tabs.emplace_back(0, std::vector<std::int64_t>{});
               else tabs.emplace_back(static_cast<int>(w), std::move(d));
             }
             std::vector<hgsse::GapSpec> gs;
             for (auto& [gmin, gmax] : gaps) {
               auto gm = opt_i64(gmax);
               if (gm && *gm < 0) throw std::invalid_argument("need 1 <= gap_min <= gap_max");
               gs.push_back(hgsse::GapSpec{gmin, gm ? *gm : hgsse::kUnbounded});
             }
             return Topology::from_patterns(std::move(tabs), std::move(gs), max_rows);
           },
           "patterns"_a, "gaps"_a, "max_rows"_a = hgsse::kDefaultMaxPatternRows,
           "Explicit tables: list of int64 (P_b, k_b-1) arrays (any row order, duplicates\n"
           "allowed) and a list of (gap_min, gap_max|None) per block boundary.")
      .def_prop_ro("k", &Topology::k)
      .def_prop_ro("n_blocks", &Topology::n_blocks)
      .def_prop_ro("block_sizes",
           [](const Topology& t) {
             std::vector<int> v;
             for (int b = 0; b < t.n_blocks(); ++b) v.push_back(t.block_size(b));
             return v;
           })
      .def("pattern_table",
           [](const Topology& t, int b) {
             if (b < 0 || b >= t.n_blocks()) throw std::out_of_range("block index out of range");
             const hgsse::PatternTable& P = t.patterns(b);
             const std::size_t rows = static_cast<std::size_t>(P.rows());
             const std::size_t w = static_cast<std::size_t>(P.width());
             auto* out = new std::int64_t[rows * w + 1];
             std::copy(P.data().begin(), P.data().end(), out);
             return owned_array<std::int64_t>(out, {rows, w});
           },
           "b"_a, "Copy of block b's pattern table, int64 (P_b, k_b - 1).")
      .def_prop_ro("gaps",
           [](const Topology& t) {
             nb::list out;
             for (const auto& g : t.gaps())
               out.append(nb::make_tuple(g.gap_min, g.bounded() ? nb::cast(g.gap_max) : nb::none()));
             return out;
           })
      .def("radices",
           [](const Topology& t, std::int64_t L, std::int64_t c) { return t.radices(L, c); },
           "L"_a, "c"_a = 1)
      .def("rank_space_size", &Topology::rank_space_size, "L"_a, "c"_a = 1)
      .def("count",
           [](const Topology& t, std::int64_t L, std::int64_t c) { return py_int_u128(t.count(L, c)); },
           "L"_a, "c"_a = 1, "Exact number of in-bounds candidates.")
      .def("decode",
           [](const Topology& t, std::uint64_t rank, std::int64_t L, std::int64_t c) -> nb::object {
             std::int64_t loci[hgsse::kMaxK], cols[hgsse::kMaxK];
             if (!t.decode(rank, L, c, loci, cols)) return nb::none();
             nb::list l, cl;
             for (int j = 0; j < t.k(); ++j) {
               l.append(loci[j]);
               cl.append(cols[j]);
             }
             return nb::make_tuple(nb::tuple(l), nb::tuple(cl));
           },
           "rank"_a, "L"_a, "c"_a = 1, "rank -> (loci, columns), or None for a hole.")
      .def("enumerate",
           [](const Topology& t, std::int64_t L, std::int64_t c, std::int64_t limit) {
             const hgsse::RankLayout lay = t.layout(L, c);
             const int k = t.k();
             std::vector<std::int64_t> ranks, loci, cols;
             bool stop = false;
             for (std::int64_t a1 = 0; a1 < L && !stop; ++a1) {
               t.for_each_placement(lay, a1, [&](const hgsse::Placement& pl) {
                 if (stop) return;
                 for (std::uint64_t q = 0; q < lay.nq; ++q) {
                   if (limit >= 0 && static_cast<std::int64_t>(ranks.size()) >= limit) {
                     stop = true;
                     return;
                   }
                   ranks.push_back(static_cast<std::int64_t>(pl.base * lay.nq + q));
                   std::uint64_t qq = q;
                   std::int64_t cc[hgsse::kMaxK];
                   for (int j = k - 1; j >= 0; --j) {
                     cc[j] = pl.loci[j] * c + static_cast<std::int64_t>(qq % static_cast<std::uint64_t>(c));
                     qq /= static_cast<std::uint64_t>(c);
                   }
                   for (int j = 0; j < k; ++j) {
                     loci.push_back(pl.loci[j]);
                     cols.push_back(cc[j]);
                   }
                 }
               });
             }
             const std::size_t n = ranks.size(), kk = static_cast<std::size_t>(k);
             auto* r = new std::int64_t[n + 1];
             auto* l = new std::int64_t[n * kk + 1];
             auto* cl = new std::int64_t[n * kk + 1];
             std::copy(ranks.begin(), ranks.end(), r);
             std::copy(loci.begin(), loci.end(), l);
             std::copy(cols.begin(), cols.end(), cl);
             return nb::make_tuple(owned_array<std::int64_t>(r, {n}),
                                   owned_array<std::int64_t>(l, {n, kk}),
                                   owned_array<std::int64_t>(cl, {n, kk}));
           },
           "L"_a, "c"_a = 1, "limit"_a = -1,
           "All in-bounds candidates in rank order via the scan's enumeration:\n"
           "(ranks (n,), loci (n,k), columns (n,k)). For tests and small L.");
}

// ---------------------------------------------------------------------------
// Statistics and counting
// ---------------------------------------------------------------------------
void bind_stats(nb::module_& m) {
  m.attr("HIST_NBINS") = hgsse::kHistBins;
  m.attr("HIST_NBINS_INNER") = hgsse::kHistInner;
  m.attr("HIST_NBINS_TAIL") = hgsse::kHistTail;
  m.def("g2",
        [](I64Vec t) {
          const hgsse::G2Result r = hgsse::g2(t.data(), table_k(t));
          return nb::make_tuple(r.g2, r.delta, r.z, r.unidentifiable);
        },
        "table"_a, "(g2, delta, z, unidentifiable) of a 2^k int64 cell table.");
  m.def("g2_upper_bound", [](I64Vec t) { return hgsse::g2_upper_bound(t.data(), table_k(t)); },
        "table"_a);
  m.def("g2_upper_bound_refined",
        [](I64Vec t) { return hgsse::g2_upper_bound_refined(t.data(), table_k(t)); }, "table"_a);
  m.def("coinfo", [](I64Vec t) { return hgsse::coinfo(t.data(), table_k(t)); }, "table"_a);
  m.def("parity", [](I64Vec t) { return hgsse::parity(t.data(), table_k(t)); }, "table"_a);
  m.def("exact_log10_p", [](I64Vec t) { return hgsse::exact_log10_p(t.data(), table_k(t)); },
        "table"_a);
  m.def("asymptotic_log10_p", &hgsse::asymptotic_log10_p, "g2"_a);
  m.def("hist_bin", &hgsse::hist_bin, "v"_a);
  m.def("nlog2n", &hgsse::nlog2n, "n"_a);
  m.def("log_fast", &hgsse::log_fast, "x"_a, "The natural log used inside g2 (fdlibm algorithm).");
  m.def("metric_score",
        [](I64Vec t, const std::string& metric) {
          const hgsse::Score s = hgsse::metric_score(hgsse::parse_metric(metric), t.data(), table_k(t));
          return nb::make_tuple(s.score, s.hist_value);
        },
        "table"_a, "metric"_a, "(scan score, histogram value).");
  m.def("mobius_superset",
        [](I64Vec n) {
          const int k = table_k(n);
          auto* out = new std::int64_t[n.shape(0)];
          std::copy(n.data(), n.data() + n.shape(0), out);
          hgsse::mobius_superset(out, k);
          return owned_array<std::int64_t>(out, {n.shape(0)});
        },
        "n"_a);
  m.def("and_monomials",
        [](const BitMatrix& bm, I64Vec cols) {
          const auto v = column_list(bm, cols);
          const int k = static_cast<int>(v.size());
          std::vector<const std::uint64_t*> ptrs;
          for (std::int64_t c : v) ptrs.push_back(bm.col(static_cast<std::size_t>(c)));
          auto* out = new std::int64_t[std::size_t{1} << k];
          hgsse::and_monomials(ptrs.data(), k, bm.used_words(), static_cast<std::int64_t>(bm.M()), out);
          return owned_array<std::int64_t>(out, {std::size_t{1} << k});
        },
        "bits"_a, "cols"_a);
  m.def("cell_table",
        [](const BitMatrix& bm, I64Vec cols) {
          const auto v = column_list(bm, cols);
          const int k = static_cast<int>(v.size());
          auto* out = new std::int64_t[std::size_t{1} << k];
          hgsse::cell_table(bm, v.data(), k, out);
          return owned_array<std::int64_t>(out, {std::size_t{1} << k});
        },
        "bits"_a, "cols"_a);
  m.def("parity_xor",
        [](const BitMatrix& bm, I64Vec cols) {
          const auto v = column_list(bm, cols);
          std::vector<std::uint64_t> acc(bm.used_words(), 0);
          for (std::int64_t c : v) {
            const std::uint64_t* p = bm.col(static_cast<std::size_t>(c));
            for (std::size_t w = 0; w < acc.size(); ++w) acc[w] ^= p[w];
          }
          return hgsse::parity_xor_form(hgsse::popcount_words(acc.data(), acc.size()),
                                        static_cast<std::int64_t>(bm.M()));
        },
        "bits"_a, "cols"_a, "1 - 2 popcount(XOR of columns) / M.");
}

// ---------------------------------------------------------------------------
// Scan
// ---------------------------------------------------------------------------
nb::dict hits_dict(const std::vector<hgsse::Hit>& hits, int k) {
  const std::size_t n = hits.size(), kk = static_cast<std::size_t>(k);
  auto* r = new std::int64_t[n + 1];
  auto* l = new std::int64_t[n * kk + 1];
  auto* c = new std::int64_t[n * kk + 1];
  auto* s = new double[n + 1];
  for (std::size_t i = 0; i < n; ++i) {
    r[i] = static_cast<std::int64_t>(hits[i].rank);
    s[i] = hits[i].score;
    for (std::size_t j = 0; j < kk; ++j) {
      l[i * kk + j] = hits[i].loci[j];
      c[i * kk + j] = hits[i].cols[j];
    }
  }
  nb::dict d;
  d["rank"] = owned_array<std::int64_t>(r, {n});
  d["loci"] = owned_array<std::int64_t>(l, {n, kk});
  d["columns"] = owned_array<std::int64_t>(c, {n, kk});
  d["score"] = owned_array<double>(s, {n});
  return d;
}

const std::uint8_t* valid_ptr(const BitMatrix& bm, const std::optional<U8Vec>& v) {
  if (!v) return nullptr;
  if (v->shape(0) != bm.n_cols()) throw std::invalid_argument("col_valid must have length n_cols");
  return v->data();
}

// Opt-in stratified histogram arguments (shared by scan_cpu and scan_cuda).
void set_strata(hgsse::ScanSpec& spec, const BitMatrix& bm, std::int64_t strat_region_size,
                const std::optional<U8Vec>& strat_col_maf_bin, int strat_n_maf_bins,
                std::vector<std::int64_t> strat_span_edges) {
  if (strat_region_size <= 0) return;
  if (!strat_col_maf_bin || strat_col_maf_bin->shape(0) != bm.n_cols())
    throw std::invalid_argument("strat_col_maf_bin must have length n_cols");
  spec.stratified_histogram = true;
  spec.strat_region_size = strat_region_size;
  spec.strat_col_maf_bin = strat_col_maf_bin->data();
  spec.strat_n_maf_bins = strat_n_maf_bins;
  spec.strat_span_edges = std::move(strat_span_edges);
}

// Stratified histogram outputs (keys 'strat_histogram', 'strat_unidentifiable').
void put_strata(nb::dict& d, const hgsse::ScanSpec& spec, const hgsse::ScanResult& res) {
  if (!spec.stratified_histogram) return;
  auto* h = new std::int64_t[res.strat_histogram.size() + 1];
  std::copy(res.strat_histogram.begin(), res.strat_histogram.end(), h);
  d["strat_histogram"] = owned_array<std::int64_t>(
      h, {static_cast<std::size_t>(res.strat_n_regions),
          static_cast<std::size_t>(res.strat_n_maf_bins),
          static_cast<std::size_t>(res.strat_n_span_bins),
          static_cast<std::size_t>(hgsse::kHistBins)});
  auto* u = new std::int64_t[res.strat_unidentifiable.size() + 1];
  std::copy(res.strat_unidentifiable.begin(), res.strat_unidentifiable.end(), u);
  d["strat_unidentifiable"] = owned_array<std::int64_t>(
      u, {static_cast<std::size_t>(res.strat_n_regions),
          static_cast<std::size_t>(res.strat_n_maf_bins),
          static_cast<std::size_t>(res.strat_n_span_bins)});
}

// M6: opt-in sample strata (scan_cpu and scan_cuda).
void set_sample_strata(hgsse::ScanSpec& spec, const BitMatrix& bm,
                       const hgsse::StratifiedBits* ss, const std::string& score) {
  if (!ss) return;
  if (&ss->bits != &bm)
    throw std::invalid_argument("with sample_strata, bits must be sample_strata.bits");
  spec.sample_strata = &ss->layout;
  if (score == "common") spec.strata_score = hgsse::StrataScore::common;
  else if (score == "sum") spec.strata_score = hgsse::StrataScore::sum_p;
  else if (score == "contrast") spec.strata_score = hgsse::StrataScore::contrast;  // M9
  else throw std::invalid_argument("strata_score must be 'common', 'sum' or 'contrast'");
}

void bind_scan(nb::module_& m) {
  m.def("scan_cpu",
        [](const BitMatrix& bm, std::int64_t c, std::optional<U8Vec> col_valid, const Topology& topo,
           const std::string& metric, std::int64_t top_k, std::optional<double> min_score,
           bool histogram, int n_threads, const std::string& path, bool g2_bound_skip,
           std::int64_t strat_region_size, std::optional<U8Vec> strat_col_maf_bin,
           int strat_n_maf_bins, std::vector<std::int64_t> strat_span_edges,
           const hgsse::StratifiedBits* sample_strata, const std::string& strata_score,
           const BitMatrix* presence, std::int64_t min_complete, bool tarone_full,
           double tarone_alpha, bool prune) {
          hgsse::ScanSpec spec;
          spec.prune = prune;                // M18 (never changes results)
          spec.tarone_full = tarone_full;    // M12 (no-op when false)
          spec.tarone_alpha = tarone_alpha;
          spec.presence = presence;          // M7.3 complete-case (no-op when None)
          spec.min_complete = min_complete;
          spec.metric = hgsse::parse_metric(metric);
          spec.top_k = top_k;
          spec.has_min_score = min_score.has_value();
          spec.min_score = min_score.value_or(0.0);
          spec.histogram = histogram;
          spec.n_threads = n_threads;
          set_sample_strata(spec, bm, sample_strata, strata_score);  // M6 (no-op when None)
          if (path == "fast") spec.path = hgsse::ScanPath::fast;
          else if (path == "simple") spec.path = hgsse::ScanPath::simple;
          else throw std::invalid_argument("path must be 'fast' or 'simple'");
          spec.g2_bound_skip = g2_bound_skip;
          set_strata(spec, bm, strat_region_size, strat_col_maf_bin, strat_n_maf_bins,
                     std::move(strat_span_edges));
          const std::uint8_t* vp = valid_ptr(bm, col_valid);
          hgsse::ScanResult res;
          {
            nb::gil_scoped_release release;
            res = hgsse::scan_cpu(bm, c, vp, topo, spec);
          }
          nb::dict d = hits_dict(res.hits, res.k);
          d["k"] = res.k;
          d["metric"] = std::string(hgsse::metric_name(res.metric));
          d["n_evaluated"] = res.n_evaluated;
          d["n_skipped_invalid"] = res.n_skipped_invalid;
          d["n_bound_skipped"] = res.n_bound_skipped;
          d["n_unidentifiable"] = res.n_unidentifiable;  // g2: every scan (M7.1)
          d["n_pruned"] = res.n_pruned;                  // M18
          d["prune_pair_rule"] = res.pair_rule;
          if (histogram) {
            auto* h = new std::int64_t[hgsse::kHistBins];
            std::copy(res.histogram.begin(), res.histogram.end(), h);
            d["histogram"] = owned_array<std::int64_t>(h, {static_cast<std::size_t>(hgsse::kHistBins)});
          } else {
            d["histogram"] = nb::none();
          }
          put_strata(d, spec, res);
          if (tarone_full) {  // M12
            auto* h = new std::int64_t[hgsse::kTaroneBins];
            std::copy(res.tarone_hist.begin(), res.tarone_hist.end(), h);
            d["tarone_hist"] = owned_array<std::int64_t>(h, {static_cast<std::size_t>(hgsse::kTaroneBins)});
            d["tarone_n_certain"] = res.tarone_n_certain;
            d["tarone_n_exact"] = res.tarone_n_exact;
            d["tarone_n_bound"] = res.tarone_n_bound;
          }
          d["seconds"] = res.seconds;
          d["n_threads"] = res.n_threads;
          d["device"] = res.device;
          d["path"] = res.path;
          return d;
        },
        "bits"_a, "c"_a, "col_valid"_a.none(), "topology"_a, "metric"_a = "g2", "top_k"_a = 100,
        "min_score"_a = nb::none(), "histogram"_a = false, "n_threads"_a = 0, "path"_a = "fast",
        "g2_bound_skip"_a = true, "strat_region_size"_a = 0,
        "strat_col_maf_bin"_a.none() = nb::none(), "strat_n_maf_bins"_a = 1,
        "strat_span_edges"_a = std::vector<std::int64_t>{},
        "sample_strata"_a.none() = nb::none(), "strata_score"_a = "common",
        "presence"_a.none() = nb::none(), "min_complete"_a = hgsse::kDefaultMinComplete,
        "tarone_full"_a = false, "tarone_alpha"_a = 0.05, "prune"_a = true,
        "Exhaustive CPU scan (spec 6). Returns a dict of hit arrays and counters.\n"
        "prune: M18 enumeration pruning (fast path, g2; never changes results; 'n_pruned').\n"
        "tarone_full: also return the M12 full-Tarone p_min histogram ('tarone_hist').\n"
        "presence: a BitMatrix with one column per locus (M7.3 complete-case counting;\n"
        "with sample_strata the stratum-sorted presence); min_complete: the unstratified\n"
        "complete-count floor (see ScanSpec).\n"
        "sample_strata: a StratifiedBits (M6 sample-side strata); bits must then be\n"
        "sample_strata.bits; strata_score 'common' | 'sum' (see ScanSpec).\n"
        "strat_region_size > 0 enables the stratified histogram (key 'strat_histogram',\n"
        "shape (n_regions, n_maf_bins, n_span_bins, HIST_NBINS)); see ScanSpec in scan_cpu.hpp.");
  m.def("rescore_rank",
        [](const BitMatrix& bm, std::int64_t c, std::optional<U8Vec> col_valid, const Topology& topo,
           const std::string& metric, std::uint64_t rank) -> nb::object {
          const hgsse::Rescored r = hgsse::rescore_rank(bm, c, valid_ptr(bm, col_valid), topo,
                                                        hgsse::parse_metric(metric), rank);
          if (!r.in_bounds) return nb::none();
          const int k = topo.k();
          nb::list l, cl, cells;
          for (int j = 0; j < k; ++j) {
            l.append(r.hit.loci[j]);
            cl.append(r.hit.cols[j]);
          }
          for (int x = 0; x < (1 << k); ++x) cells.append(r.cells[x]);
          nb::dict d;
          d["rank"] = r.hit.rank;
          d["loci"] = nb::tuple(l);
          d["columns"] = nb::tuple(cl);
          d["score"] = r.hit.score;
          d["hist_value"] = r.hist_value;
          d["valid"] = r.valid;
          d["cells"] = cells;
          return d;
        },
        "bits"_a, "c"_a, "col_valid"_a.none(), "topology"_a, "metric"_a, "rank"_a,
        "Decode one rank, recount its table and rescore it in double (None for a hole).");
}

// ---------------------------------------------------------------------------
// Calibration helpers (M4): batch hit annotation
// ---------------------------------------------------------------------------
void bind_calibration(nb::module_& m) {
  m.def("annotate_columns",
        [](const BitMatrix& bm, I64Mat cols, bool exact, int n_threads) {
          const std::size_t n = cols.shape(0), kk = cols.shape(1);
          if (kk < 1 || kk > static_cast<std::size_t>(hgsse::kMaxK))
            throw std::invalid_argument("columns must have 1..6 columns per row");
          const std::int64_t* cp = cols.data();
          for (std::size_t i = 0; i < n * kk; ++i)
            if (cp[i] < 0 || static_cast<std::size_t>(cp[i]) >= bm.n_cols())
              throw std::out_of_range("column index out of range");
          const int k = static_cast<int>(kk);
          const std::size_t nc = std::size_t{1} << k;
          auto* tab = new std::int64_t[n * nc + 1];
          auto* g2v = new double[n + 1];
          auto* dv = new double[n + 1];
          auto* zv = new double[n + 1];
          auto* un = new std::uint8_t[n + 1];
          auto* ci = new double[n + 1];
          auto* pa = new double[n + 1];
          auto* la = new double[n + 1];
          auto* le = new double[n + 1];
          {
            nb::gil_scoped_release release;
            const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
              std::int64_t* t = tab + static_cast<std::size_t>(i) * nc;
              hgsse::cell_table(bm, cp + static_cast<std::size_t>(i) * kk, k, t);
              const hgsse::G2Result r = hgsse::g2(t, k);
              g2v[i] = r.g2;
              dv[i] = r.delta;
              zv[i] = r.z;
              un[i] = r.unidentifiable ? 1 : 0;
              ci[i] = hgsse::coinfo(t, k);
              pa[i] = hgsse::parity(t, k);
              la[i] = hgsse::asymptotic_log10_p(r.g2);
              le[i] = exact ? hgsse::exact_log10_p(t, k) : std::nan("");
            }
          }
          nb::dict d;
          d["table"] = owned_array<std::int64_t>(tab, {n, nc});
          d["g2"] = owned_array<double>(g2v, {n});
          d["delta"] = owned_array<double>(dv, {n});
          d["z"] = owned_array<double>(zv, {n});
          d["unidentifiable"] = owned_array<std::uint8_t>(un, {n});
          d["coinfo"] = owned_array<double>(ci, {n});
          d["parity"] = owned_array<double>(pa, {n});
          d["log10_p"] = owned_array<double>(la, {n});
          d["log10_p_exact"] = owned_array<double>(le, {n});
          return d;
        },
        "bits"_a, "columns"_a, "exact"_a = true, "n_threads"_a = 0,
        "Batch annotation of candidates given as an (n, k) int64 column array: cell tables\n"
        "(n, 2^k) and g2, delta, z, unidentifiable, coinfo, parity, asymptotic and exact\n"
        "log10 p (NaN when exact=False). OpenMP-parallel, GIL released.");
}

// ---------------------------------------------------------------------------
// M6: sample-side strata (spec 15)
// ---------------------------------------------------------------------------
using I32Vec = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::device::cpu, nb::c_contig>;

template <typename T>
nb::ndarray<nb::numpy, T> vec_array(const std::vector<T>& v) {
  auto* out = new T[v.size() + 1];
  std::copy(v.begin(), v.end(), out);
  return owned_array<T>(out, {v.size()});
}

std::pair<int, int> strata_tables_shape(const I64Mat& t) {
  const std::size_t S = t.shape(0), n = t.shape(1);
  int k = 0;
  while ((std::size_t{1} << k) < n) ++k;
  if (n < 2 || (std::size_t{1} << k) != n || k > hgsse::kMaxK)
    throw std::invalid_argument("tables must have shape (S, 2**k) with 1 <= k <= 6");
  if (S < 1 || S > static_cast<std::size_t>(hgsse::kMaxSampleStrata))
    throw std::invalid_argument("number of strata must be in [1, 1024]");
  return {static_cast<int>(S), k};
}

// (S, 2^k) tables for the exact p / score functions: any S >= 1 (M11; the scan's layout
// limit of 1024 strata does not apply to these table functions).
std::pair<int, int> strata_tables_shape_any(const I64Mat& t) {
  const std::size_t S = t.shape(0), n = t.shape(1);
  int k = 0;
  while ((std::size_t{1} << k) < n) ++k;
  if (n < 2 || (std::size_t{1} << k) != n || k > hgsse::kMaxK)
    throw std::invalid_argument("tables must have shape (S, 2**k) with 1 <= k <= 6");
  if (S < 1 || S > (std::size_t{1} << 24)) throw std::invalid_argument("need 1 <= S <= 2^24 strata");
  return {static_cast<int>(S), k};
}

hgsse::StratExactMethod exact_method(const std::string& m) {
  if (m == "auto") return hgsse::StratExactMethod::automatic;
  if (m == "convolution") return hgsse::StratExactMethod::convolution;
  if (m == "tilted") return hgsse::StratExactMethod::tilted;
  throw std::invalid_argument("method must be 'auto', 'convolution' or 'tilted'");
}

void bind_strata(nb::module_& m) {
  m.attr("MAX_SAMPLE_STRATA") = hgsse::kMaxSampleStrata;
  m.attr("DEFAULT_MIN_STRATUM_SIZE") = hgsse::kDefaultMinStratumSize;
  nb::class_<hgsse::StratifiedBits>(m, "StratifiedBits",
      "Stratum-sorted copy of a BitMatrix (spec 15.2): stratum h occupies words\n"
      "[word_off[h], word_off[h] + n_words[h]) of every column, padding bits zero.")
      .def_prop_ro("bits", [](hgsse::StratifiedBits& s) -> BitMatrix& { return s.bits; },
                   nb::rv_policy::reference_internal)
      .def_prop_ro("n_strata", [](const hgsse::StratifiedBits& s) { return s.layout.n_strata(); })
      .def_prop_ro("sizes", [](const hgsse::StratifiedBits& s) { return vec_array(s.layout.size); },
                   nb::rv_policy::move)
      .def_prop_ro("word_off", [](const hgsse::StratifiedBits& s) { return vec_array(s.layout.word_off); },
                   nb::rv_policy::move)
      .def_prop_ro("n_words", [](const hgsse::StratifiedBits& s) { return vec_array(s.layout.n_words); },
                   nb::rv_policy::move)
      .def_prop_ro("position", [](const hgsse::StratifiedBits& s) { return vec_array(s.position); },
                   nb::rv_policy::move,
                   "position[m] = bit index of original sample m in the sorted matrix.")
      .def_prop_rw("min_stratum_size",
                   [](const hgsse::StratifiedBits& s) { return s.layout.min_stratum_size; },
                   [](hgsse::StratifiedBits& s, std::int64_t v) {
                     if (v < 0) throw std::invalid_argument("min_stratum_size must be >= 0");
                     s.layout.min_stratum_size = v;
                   })
      .def("validate", [](const hgsse::StratifiedBits& s) { hgsse::validate_strata(s.bits, s.layout); },
           "Check the layout and the padding-zero invariant (raises ValueError).")
      .def("set_contrast_groups",
           [](hgsse::StratifiedBits& s, std::vector<std::int32_t> group, int n_groups) {
             hgsse::SampleStrata st = s.layout;
             st.group = std::move(group);
             st.n_groups = n_groups;
             hgsse::validate_strata(s.bits, st);
             s.layout = std::move(st);
           },
           "group"_a, "n_groups"_a,
           "M9: mark the strata as (group x sample-stratum) cells: group[h] in [0, n_groups)\n"
           "or -1 (cell left out of the contrast, never counted).")
      .def_prop_ro("contrast_group",
                   [](const hgsse::StratifiedBits& s) { return vec_array(s.layout.group); },
                   nb::rv_policy::move)
      .def_prop_ro("n_groups", [](const hgsse::StratifiedBits& s) { return s.layout.n_groups; })
      .def("__repr__", [](const hgsse::StratifiedBits& s) {
        return "StratifiedBits(n_strata=" + std::to_string(s.layout.n_strata()) +
               ", n_cols=" + std::to_string(s.bits.n_cols()) +
               ", min_stratum_size=" + std::to_string(s.layout.min_stratum_size) + ")";
      });
  m.def("stratify_bits",
        [](const BitMatrix& bm, I32Vec labels, int n_strata, std::int64_t min_stratum_size,
           int n_threads) {
          if (labels.shape(0) != bm.M()) throw std::invalid_argument("labels must have length M");
          const std::int32_t* lp = labels.data();
          nb::gil_scoped_release release;
          return hgsse::stratify_bits(bm, lp, n_strata, min_stratum_size, n_threads);
        },
        "bits"_a, "labels"_a, "n_strata"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize,
        "n_threads"_a = 0,
        "Build the stratum-sorted matrix from int32 labels in [0, n_strata) (original order).");
  m.def("validate_strata_layout",
        [](const BitMatrix& bm, std::vector<std::int64_t> word_off, std::vector<std::int64_t> n_words,
           std::vector<std::int64_t> sizes, std::int64_t min_stratum_size) {
          hgsse::SampleStrata st;
          st.word_off = std::move(word_off);
          st.n_words = std::move(n_words);
          st.size = std::move(sizes);
          st.min_stratum_size = min_stratum_size;
          hgsse::validate_strata(bm, st);
        },
        "bits"_a, "word_off"_a, "n_words"_a, "sizes"_a, "min_stratum_size"_a = 0,
        "The scan's layout check (ranges and padding-zero invariant); raises ValueError.");
  m.def("cell_tables_stratified",
        [](const hgsse::StratifiedBits& sb, I64Vec cols, bool all_strata) {
          const auto v = column_list(sb.bits, cols);
          const int k = static_cast<int>(v.size());
          if (k > hgsse::kMaxK) throw std::invalid_argument("need 1..6 columns");
          const std::size_t S = static_cast<std::size_t>(sb.layout.n_strata());
          auto* out = new std::int64_t[(S << k) + 1];
          hgsse::cell_tables_stratified(sb.bits, sb.layout, v.data(), k, out, all_strata);
          return owned_array<std::int64_t>(out, {S, std::size_t{1} << k});
        },
        "strata"_a, "cols"_a, "all_strata"_a = true,
        "(n_strata, 2^k) per-stratum cell tables; all_strata=False leaves strata below\n"
        "min_stratum_size as zero rows (as the scan does).");
  m.def("g2_stratified",
        [](I64Mat t, std::int64_t min_stratum_size) {
          const auto [S, k] = strata_tables_shape(t);
          const std::size_t SS = static_cast<std::size_t>(S);
          auto* g = new double[SS + 1];
          auto* d0 = new double[SS + 1];
          auto* d1 = new double[SS + 1];
          auto* to = new double[SS + 1];
          auto* inf = new std::uint8_t[SS + 1];
          hgsse::StratDetail det{g, d0, d1, to, inf};
          const hgsse::StratG2Result r = hgsse::g2_stratified(t.data(), S, k, min_stratum_size, &det);
          nb::dict d;
          d["g2_common"] = r.g2_common;
          d["theta"] = r.theta;
          d["z"] = r.z;
          d["g2_sum"] = r.g2_sum;
          d["g2_het"] = r.g2_het;
          d["n_informative"] = r.n_informative;
          d["theta_infinite"] = r.theta_infinite;
          d["g2_strata"] = owned_array<double>(g, {SS});
          d["delta_null"] = owned_array<double>(d0, {SS});
          d["delta_common"] = owned_array<double>(d1, {SS});
          d["theta_obs"] = owned_array<double>(to, {SS});
          d["informative"] = owned_array<std::uint8_t>(inf, {SS});
          return d;
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize,
        "Stratified statistics of (S, 2^k) int64 tables (see reference.g2_stratified).");
  m.def("g2_stratified_upper_bound",
        [](I64Mat t, std::int64_t min_stratum_size, bool refined) {
          const auto [S, k] = strata_tables_shape(t);
          return hgsse::g2_stratified_upper_bound(t.data(), S, k, min_stratum_size, refined);
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize, "refined"_a = false);
  m.def("g2_stratified_common_bound",
        [](I64Mat t, std::int64_t min_stratum_size) {
          const auto [S, k] = strata_tables_shape(t);
          hgsse::StratSolver solver;
          solver.prepare(t.data(), S, k, min_stratum_size);
          return solver.common_bound();
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize,
        "Concavity upper bound on g2_common from the per-stratum null fits (scan skipping).");
  m.def("exact_log10_p_stratified",
        [](I64Mat t, std::int64_t min_stratum_size, const std::string& method, double switch_pairs) {
          const auto [S, k] = strata_tables_shape_any(t);
          return hgsse::exact_stratified(t.data(), S, k, min_stratum_size, exact_method(method),
                                         switch_pairs).log10_p;
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize, "method"_a = "auto",
        "switch_pairs"_a = hgsse::kExactTiltedSwitchPairs,
        "Exact conditional stratified log10 p. method: 'auto' (tilted computation above\n"
        "switch_pairs predicted convolution pair terms), 'convolution' or 'tilted' (M11).");
  m.attr("EXACT_TILTED_SWITCH_PAIRS") = hgsse::kExactTiltedSwitchPairs;
  m.attr("EXACT_TILTED_MAX_LN_ERROR") = hgsse::kExactTiltedMaxLnError;
  m.def("exact_stratified_detail",
        [](I64Mat t, std::int64_t min_stratum_size, const std::string& method, double switch_pairs) {
          const auto [S, k] = strata_tables_shape_any(t);
          const hgsse::StratExactResult r = hgsse::exact_stratified(
              t.data(), S, k, min_stratum_size, exact_method(method), switch_pairs);
          nb::dict d;
          d["log10_p"] = r.log10_p;
          d["method"] = r.method == 2 ? "tilted" : r.method == 1 ? "convolution" : "closed";
          d["fallback"] = r.fallback;
          d["error_bound"] = r.error_bound;
          d["pair_terms"] = r.pair_terms;
          d["n_windows"] = r.n_windows;
          return d;
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize, "method"_a = "auto",
        "switch_pairs"_a = hgsse::kExactTiltedSwitchPairs,
        "exact_log10_p_stratified with the computation used ('closed': <= 1 informative\n"
        "stratum), the tilted path's proven error bound on ln p, predicted convolution pair\n"
        "terms and the number of tilted convolutions.");
  m.def("exact_stratified_counters",
        []() {
          std::int64_t c[4];
          hgsse::exact_stratified_counters(c);
          nb::dict d;
          d["closed"] = c[0];
          d["convolution"] = c[1];
          d["tilted"] = c[2];
          d["fallback"] = c[3];
          return d;
        },
        "Process-wide counts of exact stratified p computations by method (fallback: tilted\n"
        "not certified, convolution used; also counted under convolution).");
  m.def("reset_exact_stratified_counters", &hgsse::reset_exact_stratified_counters);
  m.def("conditional_score_stratified",
        [](I64Mat t, std::int64_t min_stratum_size) {
          const auto [S, k] = strata_tables_shape_any(t);
          const hgsse::CondScore c = hgsse::conditional_score(t.data(), S, k, min_stratum_size);
          nb::dict d;
          d["z"] = c.z;
          d["log10_p"] = c.log10_p;
          d["sum_mean"] = c.sum_mean;
          d["sum_var"] = c.sum_var;
          d["n_informative"] = c.n_informative;
          return d;
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize,
        "Conditional score of the common effect (M11): z = sum_h E_h[u] / sqrt(sum_h Var_h[u])\n"
        "under each informative stratum's exact conditional null; log10_p = log10 2 Phi(-|z|).");
  m.def("chi2_log10_sf", &hgsse::chi2_log10_sf, "x"_a, "df"_a);
  m.def("annotate_strata",
        [](const hgsse::StratifiedBits& sb, I64Mat cols, bool exact, int n_threads) {
          const std::size_t n = cols.shape(0), kk = cols.shape(1);
          if (kk < 2 || kk > static_cast<std::size_t>(hgsse::kMaxK))
            throw std::invalid_argument("columns must have 2..6 columns per row");
          const std::int64_t* cp = cols.data();
          for (std::size_t i = 0; i < n * kk; ++i)
            if (cp[i] < 0 || static_cast<std::size_t>(cp[i]) >= sb.bits.n_cols())
              throw std::out_of_range("column index out of range");
          const int k = static_cast<int>(kk);
          const int S = sb.layout.n_strata();
          const std::size_t nc = std::size_t{1} << k, SS = static_cast<std::size_t>(S);
          const std::int64_t mins = sb.layout.min_stratum_size;
          auto* tab = new std::int64_t[n * SS * nc + 1];
          auto* gc = new double[n + 1];
          auto* th = new double[n + 1];
          auto* zz = new double[n + 1];
          auto* gs = new double[n + 1];
          auto* gh = new double[n + 1];
          auto* ni = new std::int64_t[n + 1];
          auto* lc = new double[n + 1];
          auto* ls = new double[n + 1];
          auto* lh = new double[n + 1];
          auto* le = new double[n + 1];
          auto* sg = new double[n * SS + 1];
          auto* sd0 = new double[n * SS + 1];
          auto* sd1 = new double[n * SS + 1];
          auto* sinf = new std::uint8_t[n * SS + 1];
          auto* zsc = new double[n + 1];
          auto* lsc = new double[n + 1];
          auto* mfc = new double[n + 1];
          auto* emeth = new std::int8_t[n + 1];
          {
            nb::gil_scoped_release release;
            const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
            {
              hgsse::StratSolver solver;
#pragma omp for schedule(dynamic, 4)
              for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                std::int64_t* t = tab + ii * SS * nc;
                hgsse::cell_tables_stratified(sb.bits, sb.layout, cp + ii * kk, k, t, true);
                hgsse::StratDetail det{sg + ii * SS, sd0 + ii * SS, sd1 + ii * SS, nullptr,
                                       sinf + ii * SS};
                const hgsse::StratG2Result r = solver.solve(t, S, k, mins, &det);
                gc[i] = r.g2_common;
                th[i] = r.theta;
                zz[i] = r.z;
                gs[i] = r.g2_sum;
                gh[i] = r.g2_het;
                ni[i] = r.n_informative;
                lc[i] = hgsse::asymptotic_log10_p(r.g2_common);
                ls[i] = hgsse::chi2_log10_sf(r.g2_sum, r.n_informative);
                lh[i] = hgsse::chi2_log10_sf(r.g2_het, r.n_informative - 1);
                if (exact) {
                  const hgsse::StratExactResult er = hgsse::exact_stratified(t, S, k, mins);
                  le[i] = er.log10_p;
                  emeth[i] = static_cast<std::int8_t>(er.method);
                } else {
                  le[i] = std::nan("");
                  emeth[i] = -1;
                }
                const hgsse::CondScore cs = hgsse::conditional_score(t, S, k, mins);  // M11
                zsc[i] = cs.z;
                lsc[i] = cs.log10_p;
                mfc[i] = hgsse::mean_min_fitted_cell(t, S, k, mins, sd0 + ii * SS);
              }
            }
          }
          nb::dict d;
          d["g2_common"] = owned_array<double>(gc, {n});
          d["theta"] = owned_array<double>(th, {n});
          d["z"] = owned_array<double>(zz, {n});
          d["g2_sum"] = owned_array<double>(gs, {n});
          d["g2_het"] = owned_array<double>(gh, {n});
          d["n_informative"] = owned_array<std::int64_t>(ni, {n});
          d["log10_p_common"] = owned_array<double>(lc, {n});
          d["log10_p_sum"] = owned_array<double>(ls, {n});
          d["log10_p_het"] = owned_array<double>(lh, {n});
          d["log10_p_exact"] = owned_array<double>(le, {n});
          d["strata_table"] = owned_array<std::int64_t>(tab, {n, SS, nc});
          d["strata_g2"] = owned_array<double>(sg, {n, SS});
          d["strata_delta_null"] = owned_array<double>(sd0, {n, SS});
          d["strata_delta_common"] = owned_array<double>(sd1, {n, SS});
          d["strata_informative"] = owned_array<std::uint8_t>(sinf, {n, SS});
          d["z_score"] = owned_array<double>(zsc, {n});
          d["log10_p_score"] = owned_array<double>(lsc, {n});
          d["mfc"] = owned_array<double>(mfc, {n});
          d["exact_method"] = owned_array<std::int8_t>(emeth, {n});
          return d;
        },
        "strata"_a, "columns"_a, "exact"_a = true, "n_threads"_a = 0,
        "Stratified annotation of (n, k) candidates: g2_common, theta, z, g2_sum, g2_het,\n"
        "n_informative, asymptotic log10 p (common / sum / het), exact stratified log10 p\n"
        "(NaN when exact=False) and per-stratum tables / G2 / deltas; M11: conditional score\n"
        "z_score / log10_p_score, mfc (mean smallest fitted null cell per informative stratum)\n"
        "and exact_method (0 closed, 1 convolution, 2 tilted, -1 not computed).");
}

// ---------------------------------------------------------------------------
// M7.3: complete-case counting (spec 16.5)
// ---------------------------------------------------------------------------
std::vector<std::int64_t> cc_columns(const BitMatrix& bm, const BitMatrix& pres, std::int64_t c,
                                     const I64Vec& cols) {
  const auto v = column_list(bm, cols);
  if (v.size() > static_cast<std::size_t>(hgsse::kMaxK)) throw std::invalid_argument("need 1..6 columns");
  if (c < 1 || pres.n_cols() * static_cast<std::size_t>(c) != bm.n_cols() || pres.M() != bm.M())
    throw std::invalid_argument("presence must have n_cols / c columns and the same M");
  return v;
}

void check_cc_rows(const BitMatrix& bm, const BitMatrix& pres, std::int64_t c, const I64Mat& cols,
                   std::size_t kmin) {
  const std::size_t n = cols.shape(0), kk = cols.shape(1);
  if (kk < kmin || kk > static_cast<std::size_t>(hgsse::kMaxK))
    throw std::invalid_argument("columns must have 1..6 columns per row (2..6 with strata)");
  if (c < 1 || pres.n_cols() * static_cast<std::size_t>(c) != bm.n_cols() || pres.M() != bm.M())
    throw std::invalid_argument("presence must have n_cols / c columns and the same M");
  const std::int64_t* cp = cols.data();
  for (std::size_t i = 0; i < n * kk; ++i)
    if (cp[i] < 0 || static_cast<std::size_t>(cp[i]) >= bm.n_cols())
      throw std::out_of_range("column index out of range");
}

void bind_complete_case(nb::module_& m) {
  m.attr("DEFAULT_MIN_COMPLETE") = hgsse::kDefaultMinComplete;
  m.def("validate_presence",
        [](const BitMatrix& bm, const BitMatrix& pres, std::int64_t c) {
          hgsse::validate_presence(bm, pres, c);
        },
        "bits"_a, "presence"_a, "c"_a,
        "Check a presence matrix against value bits (one column per locus, same M, padding\n"
        "zero, value bits only where present); raises ValueError.");
  m.def("and_monomials_cc",
        [](const BitMatrix& bm, const BitMatrix& pres, std::int64_t c, I64Vec cols) {
          const auto v = cc_columns(bm, pres, c, cols);
          const int k = static_cast<int>(v.size());
          const std::uint64_t* vp[16];
          const std::uint64_t* pp[16];
          for (int j = 0; j < k; ++j) {
            vp[j] = bm.col(static_cast<std::size_t>(v[j]));
            pp[j] = pres.col(static_cast<std::size_t>(v[j] / c));
          }
          auto* out = new std::int64_t[std::size_t{1} << k];
          hgsse::and_monomials_cc(vp, pp, k, 0, bm.used_words(), out);
          return owned_array<std::int64_t>(out, {std::size_t{1} << k});
        },
        "bits"_a, "presence"_a, "c"_a, "cols"_a,
        "Complete-case AND-monomials N(T) = popcount(AND_{j in T} v_j AND_{j not in T} p_j).");
  m.def("cell_table_cc",
        [](const BitMatrix& bm, const BitMatrix& pres, std::int64_t c, I64Vec cols) {
          const auto v = cc_columns(bm, pres, c, cols);
          const int k = static_cast<int>(v.size());
          auto* out = new std::int64_t[std::size_t{1} << k];
          hgsse::cell_table_cc(bm, pres, c, v.data(), k, out);
          return owned_array<std::int64_t>(out, {std::size_t{1} << k});
        },
        "bits"_a, "presence"_a, "c"_a, "cols"_a, "Complete-case cell table (2^k int64).");
  m.def("cell_tables_stratified_cc",
        [](const hgsse::StratifiedBits& sb, const hgsse::StratifiedBits& sp, std::int64_t c,
           I64Vec cols, bool all_strata) {
          const auto v = cc_columns(sb.bits, sp.bits, c, cols);
          const int k = static_cast<int>(v.size());
          const std::size_t S = static_cast<std::size_t>(sb.layout.n_strata());
          auto* out = new std::int64_t[(S << k) + 1];
          hgsse::cell_tables_stratified_cc(sb.bits, sp.bits, c, sb.layout, v.data(), k, out,
                                           all_strata);
          return owned_array<std::int64_t>(out, {S, std::size_t{1} << k});
        },
        "strata"_a, "presence_strata"_a, "c"_a, "cols"_a, "all_strata"_a = true,
        "(n_strata, 2^k) per-stratum complete-case tables of stratum-sorted bits and presence.");
  m.def("annotate_columns_cc",
        [](const BitMatrix& bm, const BitMatrix& pres, std::int64_t c, I64Mat cols,
           std::int64_t min_complete, bool exact, int n_threads) {
          check_cc_rows(bm, pres, c, cols, 1);
          const std::size_t n = cols.shape(0), kk = cols.shape(1);
          const std::int64_t* cp = cols.data();
          const int k = static_cast<int>(kk);
          const std::size_t nc = std::size_t{1} << k;
          auto* tab = new std::int64_t[n * nc + 1];
          auto* g2v = new double[n + 1];
          auto* dv = new double[n + 1];
          auto* zv = new double[n + 1];
          auto* un = new std::uint8_t[n + 1];
          auto* ci = new double[n + 1];
          auto* pa = new double[n + 1];
          auto* la = new double[n + 1];
          auto* le = new double[n + 1];
          auto* mc = new std::int64_t[n + 1];
          {
            nb::gil_scoped_release release;
            const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 16) num_threads(nt)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
              std::int64_t* t = tab + static_cast<std::size_t>(i) * nc;
              hgsse::cell_table_cc(bm, pres, c, cp + static_cast<std::size_t>(i) * kk, k, t);
              std::int64_t tot = 0;
              for (std::size_t x = 0; x < nc; ++x) tot += t[x];
              mc[i] = tot;
              const bool inf = hgsse::table_informative(t, k, min_complete);
              const hgsse::G2Result r = inf ? hgsse::g2(t, k) : hgsse::G2Result{};
              g2v[i] = r.g2;
              dv[i] = r.delta;
              zv[i] = r.z;
              un[i] = inf ? 0 : 1;
              ci[i] = tot > 0 ? hgsse::coinfo(t, k) : 0.0;
              pa[i] = tot > 0 ? hgsse::parity(t, k) : 0.0;
              la[i] = hgsse::asymptotic_log10_p(r.g2);
              le[i] = !exact ? std::nan("") : inf ? hgsse::exact_log10_p(t, k) : 0.0;
            }
          }
          nb::dict d;
          d["table"] = owned_array<std::int64_t>(tab, {n, nc});
          d["g2"] = owned_array<double>(g2v, {n});
          d["delta"] = owned_array<double>(dv, {n});
          d["z"] = owned_array<double>(zv, {n});
          d["unidentifiable"] = owned_array<std::uint8_t>(un, {n});
          d["coinfo"] = owned_array<double>(ci, {n});
          d["parity"] = owned_array<double>(pa, {n});
          d["log10_p"] = owned_array<double>(la, {n});
          d["log10_p_exact"] = owned_array<double>(le, {n});
          d["m_complete"] = owned_array<std::int64_t>(mc, {n});
          return d;
        },
        "bits"_a, "presence"_a, "c"_a, "columns"_a, "min_complete"_a = hgsse::kDefaultMinComplete,
        "exact"_a = true, "n_threads"_a = 0,
        "annotate_columns on complete-case tables, plus m_complete. Candidates that are not\n"
        "informative (m_complete < min_complete or unidentifiable) get g2 = delta = z = 0,\n"
        "unidentifiable = 1 and log10 p = 0, exactly as the scan scores them.");
  m.def("annotate_strata_cc",
        [](const hgsse::StratifiedBits& sb, const hgsse::StratifiedBits& sp, std::int64_t c,
           I64Mat cols, bool exact, int n_threads) {
          check_cc_rows(sb.bits, sp.bits, c, cols, 2);
          const std::size_t n = cols.shape(0), kk = cols.shape(1);
          const std::int64_t* cp = cols.data();
          const int k = static_cast<int>(kk);
          const int S = sb.layout.n_strata();
          const std::size_t nc = std::size_t{1} << k, SS = static_cast<std::size_t>(S);
          const std::int64_t mins = sb.layout.min_stratum_size;
          auto* tab = new std::int64_t[n * SS * nc + 1];
          auto* gc = new double[n + 1];
          auto* th = new double[n + 1];
          auto* zz = new double[n + 1];
          auto* gs = new double[n + 1];
          auto* gh = new double[n + 1];
          auto* ni = new std::int64_t[n + 1];
          auto* lc = new double[n + 1];
          auto* ls = new double[n + 1];
          auto* lh = new double[n + 1];
          auto* le = new double[n + 1];
          auto* sg = new double[n * SS + 1];
          auto* sd0 = new double[n * SS + 1];
          auto* sd1 = new double[n * SS + 1];
          auto* sinf = new std::uint8_t[n * SS + 1];
          auto* zsc = new double[n + 1];
          auto* lsc = new double[n + 1];
          auto* mfc = new double[n + 1];
          auto* emeth = new std::int8_t[n + 1];
          {
            nb::gil_scoped_release release;
            const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
            {
              hgsse::StratSolver solver;
#pragma omp for schedule(dynamic, 4)
              for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                std::int64_t* t = tab + ii * SS * nc;
                hgsse::cell_tables_stratified_cc(sb.bits, sp.bits, c, sb.layout, cp + ii * kk, k,
                                                 t, true);
                hgsse::StratDetail det{sg + ii * SS, sd0 + ii * SS, sd1 + ii * SS, nullptr,
                                       sinf + ii * SS};
                const hgsse::StratG2Result r = solver.solve(t, S, k, mins, &det);
                gc[i] = r.g2_common;
                th[i] = r.theta;
                zz[i] = r.z;
                gs[i] = r.g2_sum;
                gh[i] = r.g2_het;
                ni[i] = r.n_informative;
                lc[i] = hgsse::asymptotic_log10_p(r.g2_common);
                ls[i] = hgsse::chi2_log10_sf(r.g2_sum, r.n_informative);
                lh[i] = hgsse::chi2_log10_sf(r.g2_het, r.n_informative - 1);
                if (exact) {
                  const hgsse::StratExactResult er = hgsse::exact_stratified(t, S, k, mins);
                  le[i] = er.log10_p;
                  emeth[i] = static_cast<std::int8_t>(er.method);
                } else {
                  le[i] = std::nan("");
                  emeth[i] = -1;
                }
                const hgsse::CondScore cs = hgsse::conditional_score(t, S, k, mins);  // M11
                zsc[i] = cs.z;
                lsc[i] = cs.log10_p;
                mfc[i] = hgsse::mean_min_fitted_cell(t, S, k, mins, sd0 + ii * SS);
              }
            }
          }
          nb::dict d;
          d["g2_common"] = owned_array<double>(gc, {n});
          d["theta"] = owned_array<double>(th, {n});
          d["z"] = owned_array<double>(zz, {n});
          d["g2_sum"] = owned_array<double>(gs, {n});
          d["g2_het"] = owned_array<double>(gh, {n});
          d["n_informative"] = owned_array<std::int64_t>(ni, {n});
          d["log10_p_common"] = owned_array<double>(lc, {n});
          d["log10_p_sum"] = owned_array<double>(ls, {n});
          d["log10_p_het"] = owned_array<double>(lh, {n});
          d["log10_p_exact"] = owned_array<double>(le, {n});
          d["strata_table"] = owned_array<std::int64_t>(tab, {n, SS, nc});
          d["strata_g2"] = owned_array<double>(sg, {n, SS});
          d["strata_delta_null"] = owned_array<double>(sd0, {n, SS});
          d["strata_delta_common"] = owned_array<double>(sd1, {n, SS});
          d["strata_informative"] = owned_array<std::uint8_t>(sinf, {n, SS});
          d["z_score"] = owned_array<double>(zsc, {n});
          d["log10_p_score"] = owned_array<double>(lsc, {n});
          d["mfc"] = owned_array<double>(mfc, {n});
          d["exact_method"] = owned_array<std::int8_t>(emeth, {n});
          return d;
        },
        "strata"_a, "presence_strata"_a, "c"_a, "columns"_a, "exact"_a = true, "n_threads"_a = 0,
        "annotate_strata on per-stratum complete-case tables (a stratum is informative iff\n"
        "its complete count >= min_stratum_size and its table is identifiable).");
}

// ---------------------------------------------------------------------------
// M9: group contrast (plan 18)
// ---------------------------------------------------------------------------
using I32Arr = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::device::cpu, nb::c_contig>;

hgsse::SampleStrata contrast_layout_for_tables(std::size_t S, const I32Arr& group, int n_groups,
                                               std::int64_t min_size) {
  if (group.shape(0) != S) throw std::invalid_argument("group must have one entry per table");
  hgsse::SampleStrata st;
  st.size.assign(S, 0);  // only n_strata(), group, n_groups and min_stratum_size are used
  st.word_off.assign(S, 0);
  st.n_words.assign(S, 0);
  st.group.assign(group.data(), group.data() + S);
  st.n_groups = n_groups;
  st.min_stratum_size = min_size;
  if (n_groups < 2 || n_groups > hgsse::kMaxSampleStrata)
    throw std::invalid_argument("a contrast needs 2..1024 groups");
  for (const std::int32_t g : st.group)
    if (g < -1 || g >= n_groups) throw std::invalid_argument("contrast group out of range");
  return st;
}

hgsse::ContrastExactMethod contrast_exact_method(const std::string& m) {
  if (m == "auto") return hgsse::ContrastExactMethod::automatic;
  if (m == "enumeration") return hgsse::ContrastExactMethod::enumeration;
  if (m == "tilted") return hgsse::ContrastExactMethod::tilted;
  throw std::invalid_argument("method must be 'auto', 'enumeration' or 'tilted'");
}

const char* contrast_method_name(int m) {
  return m == 2 ? "tilted" : m == 1 ? "enumeration" : "trivial";
}

void bind_contrast(nb::module_& m) {
  m.def("g2_contrast",
        [](I64Mat t, I32Arr group, int n_groups, std::int64_t min_size, std::int64_t max_points) {
          const auto [S, k] = strata_tables_shape(t);
          const hgsse::SampleStrata st = contrast_layout_for_tables(static_cast<std::size_t>(S),
                                                                    group, n_groups, min_size);
          const std::size_t G = static_cast<std::size_t>(n_groups);
          auto* th = new double[G + 1];
          auto* g2 = new double[G + 1];
          auto* ni = new std::int32_t[G + 1];
          auto* tab = new std::int64_t[(G << k) + 1];
          hgsse::ContrastDetail det{th, g2, ni, tab};
          hgsse::ContrastSolver solver;
          const hgsse::ContrastResult r = solver.solve(t.data(), st, k, &det, true);
          nb::dict d;
          d["g2_contrast"] = r.g2_contrast;
          d["z"] = r.z;
          d["theta_diff"] = r.theta_diff;
          d["df"] = r.df;
          d["n_groups_informative"] = r.n_groups_informative;
          d["n_cells_informative"] = r.n_cells_informative;
          d["g2_sum"] = r.g2_sum;
          d["g2_common"] = r.g2_common;
          d["theta_common"] = r.theta_common;
          d["theta"] = owned_array<double>(th, {G});
          d["g2"] = owned_array<double>(g2, {G});
          d["n_informative"] = owned_array<std::int32_t>(ni, {G});
          d["group_table"] = owned_array<std::int64_t>(tab, {G, std::size_t{1} << k});
          const hgsse::ContrastExact ex = hgsse::exact_log10_p_contrast(t.data(), st, k, max_points);
          d["log10_p_exact"] = ex.log10_p;
          d["exact_capped"] = ex.capped;
          d["g2_het"] = r.g2_het;
          return d;
        },
        "tables"_a, "group"_a, "n_groups"_a, "min_size"_a = hgsse::kDefaultMinStratumSize,
        "max_points"_a = hgsse::kDefaultContrastExactMaxPoints,
        "Group contrast of (S, 2^k) cell tables, group[h] in [0, n_groups) or -1 (see\n"
        "hgsse.reference.g2_contrast). log10_p_exact: exact conditional p (M9c: any number of\n"
        "groups, with or without strata; NaN with exact_capped=True beyond max_points).");
  m.def("exact_log10_p_contrast",
        [](I64Mat t, I32Arr group, int n_groups, std::int64_t min_size, std::int64_t max_points,
           const std::string& method, double switch_work) {
          const auto [S, k] = strata_tables_shape(t);
          const hgsse::SampleStrata st = contrast_layout_for_tables(static_cast<std::size_t>(S),
                                                                    group, n_groups, min_size);
          const hgsse::ContrastExactMethod meth = contrast_exact_method(method);
          hgsse::ContrastExact ex;
          {
            nb::gil_scoped_release release;
            ex = hgsse::exact_log10_p_contrast(t.data(), st, k, max_points, meth, switch_work);
          }
          nb::dict d;
          d["log10_p"] = ex.log10_p;
          d["capped"] = ex.capped;
          d["work"] = ex.work;
          d["method"] = contrast_method_name(ex.method);
          d["fallback"] = ex.fallback;
          d["error_bound"] = ex.error_bound;
          d["predicted_work"] = ex.predicted_work;
          d["n_windows"] = ex.n_windows;
          return d;
        },
        "tables"_a, "group"_a, "n_groups"_a, "min_size"_a = hgsse::kDefaultMinStratumSize,
        "max_points"_a = hgsse::kDefaultContrastExactMaxPoints, "method"_a = "auto",
        "switch_work"_a = -1.0,
        "Exact conditional log10 p of homogeneity of the groups' k-way terms (cell tables\n"
        "(S, 2^k), group[h] in [0, n_groups) or -1); see hgsse.reference.\n"
        "exact_log10_p_contrast_cells. method: 'auto' (two groups: tilted windows when the\n"
        "predicted enumeration work exceeds switch_work, default (< 0) max_points, or when the\n"
        "enumeration is capped; M15), 'enumeration' (M9c) or 'tilted'. Returns dict(log10_p,\n"
        "capped, work, method ('trivial' | 'enumeration' | 'tilted'), fallback (tilted not\n"
        "certified), error_bound (tilted: proven bound on |ln p error|), predicted_work,\n"
        "n_windows).");
  m.def("exact_contrast_counters",
        []() {
          std::int64_t c[5];
          hgsse::exact_contrast_counters(c);
          nb::dict d;
          d["trivial"] = c[0];
          d["enumeration"] = c[1];
          d["tilted"] = c[2];
          d["fallback"] = c[3];
          d["capped"] = c[4];
          return d;
        },
        "Process-wide counts of exact contrast p computations by method (M15).");
  m.def("reset_exact_contrast_counters", []() { hgsse::reset_exact_contrast_counters(); });
  m.def("exact_log10_p_contrast2",
        [](I64Vec t0, I64Vec t1, std::int64_t min_size) {
          const std::size_t n = t0.shape(0);
          int k = 0;
          while ((std::size_t{1} << k) < n) ++k;
          if (n < 2 || (std::size_t{1} << k) != n || k > hgsse::kMaxK || t1.shape(0) != n)
            throw std::invalid_argument("tables must both have 2**k entries, 1 <= k <= 6");
          return hgsse::exact_log10_p_contrast2(t0.data(), t1.data(), k, min_size);
        },
        "table0"_a, "table1"_a, "min_size"_a = hgsse::kDefaultMinStratumSize);
  m.def("annotate_contrast",
        [](const hgsse::StratifiedBits& sb, I64Mat cols, bool exact, int n_threads,
           const hgsse::StratifiedBits* sp, std::int64_t c, std::int64_t max_points,
           const std::string& method, double switch_work) {
          if (!sb.layout.has_groups()) throw std::invalid_argument("the strata carry no contrast groups");
          const hgsse::ContrastExactMethod meth = contrast_exact_method(method);
          if (sp) {
            check_cc_rows(sb.bits, sp->bits, c, cols, 2);
          } else {
            const std::size_t kk0 = cols.shape(1);
            if (kk0 < 2 || kk0 > static_cast<std::size_t>(hgsse::kMaxK))
              throw std::invalid_argument("columns must have 2..6 columns per row");
            for (std::size_t i = 0; i < cols.shape(0) * kk0; ++i)
              if (cols.data()[i] < 0 || static_cast<std::size_t>(cols.data()[i]) >= sb.bits.n_cols())
                throw std::out_of_range("column index out of range");
          }
          const std::size_t n = cols.shape(0), kk = cols.shape(1);
          const std::int64_t* cp = cols.data();
          const int k = static_cast<int>(kk);
          const hgsse::SampleStrata& st = sb.layout;
          const std::size_t S = static_cast<std::size_t>(st.n_strata());
          const std::size_t G = static_cast<std::size_t>(st.n_groups);
          const std::size_t nc = std::size_t{1} << k;
          auto* tab = new std::int64_t[n * S * nc + 1];
          auto* gtab = new std::int64_t[n * G * nc + 1];
          auto* gc = new double[n + 1];
          auto* zz = new double[n + 1];
          auto* td = new double[n + 1];
          auto* df = new std::int64_t[n + 1];
          auto* ngi = new std::int64_t[n + 1];
          auto* nci = new std::int64_t[n + 1];
          auto* gs = new double[n + 1];
          auto* gcom = new double[n + 1];
          auto* thc = new double[n + 1];
          auto* lp = new double[n + 1];
          auto* le = new double[n + 1];
          auto* lcap = new std::uint8_t[n + 1];
          auto* emeth = new std::int8_t[n + 1];
          auto* thg = new double[n * G + 1];
          auto* g2g = new double[n * G + 1];
          auto* nig = new std::int32_t[n * G + 1];
          {
            nb::gil_scoped_release release;
            const int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
            {
              hgsse::ContrastSolver solver;
#pragma omp for schedule(dynamic, 4)
              for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
                const std::size_t ii = static_cast<std::size_t>(i);
                std::int64_t* t = tab + ii * S * nc;
                if (sp)
                  hgsse::cell_tables_stratified_cc(sb.bits, sp->bits, c, st, cp + ii * kk, k, t, false);
                else
                  hgsse::cell_tables_stratified(sb.bits, st, cp + ii * kk, k, t, false);
                hgsse::ContrastDetail det{thg + ii * G, g2g + ii * G, nig + ii * G,
                                          gtab + ii * G * nc};
                const hgsse::ContrastResult r = solver.solve(t, st, k, &det, true);
                gc[i] = r.g2_contrast;
                zz[i] = r.z;
                td[i] = r.theta_diff;
                df[i] = r.df;
                ngi[i] = r.n_groups_informative;
                nci[i] = r.n_cells_informative;
                gs[i] = r.g2_sum;
                gcom[i] = r.g2_common;
                thc[i] = r.theta_common;
                lp[i] = hgsse::chi2_log10_sf(r.g2_contrast, r.df);
                if (exact) {
                  const hgsse::ContrastExact ex =
                      hgsse::exact_log10_p_contrast(t, st, k, max_points, meth, switch_work);
                  le[i] = ex.log10_p;
                  lcap[i] = ex.capped ? 1 : 0;
                  emeth[i] = static_cast<std::int8_t>(ex.method);
                } else {
                  le[i] = std::nan("");
                  lcap[i] = 0;
                  emeth[i] = -1;
                }
              }
            }
          }
          nb::dict d;
          d["g2_contrast"] = owned_array<double>(gc, {n});
          d["z_contrast"] = owned_array<double>(zz, {n});
          d["theta_diff"] = owned_array<double>(td, {n});
          d["df"] = owned_array<std::int64_t>(df, {n});
          d["n_informative_groups"] = owned_array<std::int64_t>(ngi, {n});
          d["n_informative_cells"] = owned_array<std::int64_t>(nci, {n});
          d["g2_sum"] = owned_array<double>(gs, {n});
          d["g2_common"] = owned_array<double>(gcom, {n});
          d["theta_common"] = owned_array<double>(thc, {n});
          d["log10_p_contrast"] = owned_array<double>(lp, {n});
          d["log10_p_exact"] = owned_array<double>(le, {n});
          d["exact_capped"] = owned_array<std::uint8_t>(lcap, {n});
          d["exact_method"] = owned_array<std::int8_t>(emeth, {n});
          d["theta_group"] = owned_array<double>(thg, {n, G});
          d["g2_group"] = owned_array<double>(g2g, {n, G});
          d["n_informative_cells_group"] = owned_array<std::int32_t>(nig, {n, G});
          d["group_table"] = owned_array<std::int64_t>(gtab, {n, G, nc});
          d["cell_table"] = owned_array<std::int64_t>(tab, {n, S, nc});
          return d;
        },
        "strata"_a, "columns"_a, "exact"_a = true, "n_threads"_a = 0,
        "presence_strata"_a.none() = nb::none(), "c"_a = 1,
        "max_points"_a = hgsse::kDefaultContrastExactMaxPoints, "method"_a = "auto",
        "switch_work"_a = -1.0,
        "M9 contrast annotation of (n, k) candidates on contrast-cell strata (complete-case\n"
        "tables when presence_strata is given): g2_contrast, z_contrast, theta_diff, df,\n"
        "n_informative_groups, per-group theta / g2 / tables, chi^2_df log10 p and the\n"
        "exact conditional log10 p (M9c: every design; NaN if exact=False, or with\n"
        "exact_capped=1 when the work exceeds max_points), and exact_method (int8: -1 not\n"
        "computed, 0 trivial (p = 1), 1 enumeration, 2 tilted; M15; method / switch_work as\n"
        "in exact_log10_p_contrast).");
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

// ---------------------------------------------------------------------------
// CUDA scan (M2/M3). cuda_device_count() exists in every build (0 without CUDA).
// ---------------------------------------------------------------------------
void bind_cuda(nb::module_& m) {
#if HGSSE_HAS_CUDA
  m.def("cuda_device_count", []() { return hgsse::cuda_device_count(); },
        "Number of usable CUDA devices (0 if no driver / device).");
  m.def("cuda_device_name", &hgsse::cuda_device_name, "device"_a = 0);
  m.def("scan_cuda",
        [](const BitMatrix& bm, std::int64_t c, std::optional<U8Vec> col_valid, const Topology& topo,
           const std::string& metric, std::int64_t top_k, std::optional<double> min_score,
           bool histogram, int device, int block_threads, std::int64_t capacity, double margin,
           std::int64_t initial_batch, double target_launch_seconds, int host_threads,
           int variant, bool debug_verify, bool debug_screen_all, bool debug_rows,
           std::int64_t strat_region_size, std::optional<U8Vec> strat_col_maf_bin,
           int strat_n_maf_bins, std::vector<std::int64_t> strat_span_edges,
           const hgsse::StratifiedBits* sample_strata, const std::string& strata_score) {
          hgsse::ScanSpec spec;
          spec.metric = hgsse::parse_metric(metric);
          spec.top_k = top_k;
          spec.has_min_score = min_score.has_value();
          spec.min_score = min_score.value_or(0.0);
          spec.histogram = histogram;
          spec.n_threads = host_threads;
          set_sample_strata(spec, bm, sample_strata, strata_score);  // M6 (no-op when None)
          set_strata(spec, bm, strat_region_size, strat_col_maf_bin, strat_n_maf_bins,
                     std::move(strat_span_edges));
          hgsse::CudaScanOptions opt;
          opt.device = device;
          opt.block_threads = block_threads;
          opt.capacity = capacity;
          opt.margin = margin;
          opt.initial_batch = initial_batch;
          opt.target_launch_seconds = target_launch_seconds;
          opt.host_threads = host_threads;
          opt.variant = variant;
          opt.debug_verify = debug_verify;
          opt.debug_screen_all = debug_screen_all;
          std::vector<double> rows;
          if (debug_rows) {
            opt.debug_verify = true;
            opt.debug_rows = &rows;
          }
          const std::uint8_t* vp = valid_ptr(bm, col_valid);
          hgsse::ScanResult res;
          hgsse::CudaScanStats st;
          {
            nb::gil_scoped_release release;
            res = hgsse::scan_cuda(bm, c, vp, topo, spec, opt, &st);
          }
          nb::dict d = hits_dict(res.hits, res.k);
          d["k"] = res.k;
          d["metric"] = std::string(hgsse::metric_name(res.metric));
          d["n_evaluated"] = res.n_evaluated;
          d["n_skipped_invalid"] = res.n_skipped_invalid;
          d["n_unidentifiable"] = res.n_unidentifiable;  // g2: every scan, as CPU (M7.1)
          if (histogram) {
            auto* h = new std::int64_t[hgsse::kHistBins];
            std::copy(res.histogram.begin(), res.histogram.end(), h);
            d["histogram"] = owned_array<std::int64_t>(h, {static_cast<std::size_t>(hgsse::kHistBins)});
          } else {
            d["histogram"] = nb::none();
          }
          put_strata(d, spec, res);
          d["seconds"] = res.seconds;
          d["n_threads"] = res.n_threads;
          d["device"] = res.device;
          d["path"] = res.path;
          nb::dict s;
          s["n_survivors"] = st.n_survivors;
          s["n_overflow_rescored"] = st.n_overflow_rescored;
          s["n_launches"] = st.n_launches;
          s["n_overflows"] = st.n_overflows;
          s["n_splits"] = st.n_splits;
          s["n_verified"] = st.n_verified;
          s["n_rescore_skipped"] = st.n_rescore_skipped;
          s["kernel_seconds"] = st.kernel_seconds;
          s["rescore_seconds"] = st.rescore_seconds;
          s["setup_seconds"] = st.setup_seconds;
          s["histogram_exact"] = st.histogram_exact;
          s["histogram_fraction"] = st.histogram_fraction;
          s["device_name"] = st.device_name;
          d["cuda_stats"] = s;
          if (debug_rows) {
            const std::size_t n = rows.size() / 7;
            auto* r = new double[rows.size() + 1];
            std::copy(rows.begin(), rows.end(), r);
            d["debug_rows"] = owned_array<double>(r, {n, std::size_t{7}});
          }
          return d;
        },
        "bits"_a, "c"_a, "col_valid"_a.none(), "topology"_a, "metric"_a = "g2", "top_k"_a = 100,
        "min_score"_a = nb::none(), "histogram"_a = false, "device"_a = 0,
        "block_threads"_a = 256, "capacity"_a = 1 << 20, "margin"_a = 1e-3,
        "initial_batch"_a = 0, "target_launch_seconds"_a = 0.15, "host_threads"_a = 0,
        "variant"_a = 0, "debug_verify"_a = false, "debug_screen_all"_a = false,
        "debug_rows"_a = false, "strat_region_size"_a = 0,
        "strat_col_maf_bin"_a.none() = nb::none(), "strat_n_maf_bins"_a = 1,
        "strat_span_edges"_a = std::vector<std::int64_t>{},
        "sample_strata"_a.none() = nb::none(), "strata_score"_a = "common",
        "Exhaustive GPU scan (spec 6): same hits and counters as scan_cpu; GPU options and\n"
        "statistics in d['cuda_stats']. strat_* as scan_cpu (g2 only on the GPU; the\n"
        "stratified histogram is approximate like the global g2 histogram).\n"
        "sample_strata / strata_score as scan_cpu (M6; bits must be sample_strata.bits).");
#else
  m.def("cuda_device_count", []() { return 0; },
        "Number of usable CUDA devices (always 0: built without CUDA).");
#endif
}


// ---------------------------------------------------------------------------
// M12 full Tarone testability (core/tarone.hpp)
// ---------------------------------------------------------------------------
using I64Any = nb::ndarray<const std::int64_t, nb::device::cpu, nb::c_contig>;

void bind_tarone(nb::module_& m) {
  m.attr("TARONE_NBINS") = hgsse::kTaroneBins;
  m.attr("TARONE_LO") = hgsse::kTaroneLo;
  m.attr("TARONE_BIN_WIDTH") = hgsse::kTaroneBinWidth;
  m.attr("TARONE_MARGIN") = hgsse::kTaroneMargin;
  m.def("tarone_bin", &hgsse::tarone_bin, "log10_lower_bound"_a,
        "Tarone histogram bin of a lower bound on log10 p_min (margin applied).");
  m.def("tarone_solve",
        [](I64Any hist, double alpha) {
          if (hist.ndim() != 1) throw std::invalid_argument("hist must be 1-d");
          const auto r = hgsse::tarone_solve(hist.data(), static_cast<int>(hist.shape(0)), alpha);
          return std::make_pair(r.j, r.family);
        },
        "hist"_a, "alpha"_a,
        "(j, family): the full-Tarone denominator j = min{j >= 1 : count(alpha / j) <= j} and "
        "the count at the final threshold, from a Tarone histogram (TARONE_NBINS counts).");
  m.def("tarone_log10_p_min",
        [](I64Any t, std::int64_t min_stratum_size, int n_threads, std::optional<double> log10_cut) {
          // (n, 2^k): unstratified exact p_min; (n, S, 2^k): stratified (endpoint formula).
          if (t.ndim() != 2 && t.ndim() != 3)
            throw std::invalid_argument("tables must have shape (n, 2^k) or (n, S, 2^k)");
          const std::size_t n = t.shape(0);
          const bool strat = t.ndim() == 3;
          const std::size_t S = strat ? t.shape(1) : 1;
          const std::size_t size = t.shape(t.ndim() - 1);
          int k = 0;
          while ((std::size_t{1} << k) < size) ++k;
          if ((std::size_t{1} << k) != size || k < 1 || k > hgsse::kMaxK)
            throw std::invalid_argument("last axis must have 2^k entries, k in 1..6");
          const std::int64_t* p = t.data();
          auto* out = new double[n + 1];
          {
            nb::gil_scoped_release release;
            std::string err;
            // log10_cut: scan semantics (lower bounds; -inf = p_min provably <= 10^cut).
            hgsse::LnFact lf;
            if (log10_cut) {
              std::int64_t mx = 0;
              for (std::size_t i = 0; i < n * S * size; ++i) mx = std::max(mx, p[i]);
              lf = hgsse::LnFact(std::min<std::int64_t>(mx, std::int64_t{1} << 22));
            }
            const double ln_cut = log10_cut ? *log10_cut * std::log(10.0) : 0.0;
#pragma omp parallel for schedule(dynamic, 8) num_threads(n_threads > 0 ? n_threads : omp_get_max_threads())
            for (std::size_t i = 0; i < n; ++i) {
              try {
                const std::int64_t* row = p + i * S * size;
                if (log10_cut) {
                  hgsse::TaroneEval ev(&lf, ln_cut);
                  out[i] = strat ? ev.strata(row, static_cast<int>(S), k, min_stratum_size).log10_p
                                 : ev.table(row, k).log10_p;
                  continue;
                }
                out[i] = strat ? hgsse::log10_p_min_stratified(row, static_cast<int>(S), k,
                                                               min_stratum_size)
                               : hgsse::log10_p_min(row, k);
              } catch (const std::exception& e) {
#pragma omp critical
                err = e.what();
                out[i] = std::nan("");
              }
            }
            if (!err.empty()) {
              delete[] out;
              throw std::invalid_argument(err);
            }
          }
          return owned_array<double>(out, {n});
        },
        "tables"_a, "min_stratum_size"_a = hgsse::kDefaultMinStratumSize, "n_threads"_a = 0,
        "log10_cut"_a.none() = nb::none(),
        "log10 of the smallest attainable exact conditional p (M12) per table: (n, 2^k)\n"
        "unstratified (exact); (n, S, 2^k) per-stratum tables (stratified test).\n"
        "log10_cut: the scan's evaluation instead (a lower bound; -inf when p_min is provably\n"
        "<= 10^log10_cut; one-point supports give 0).");
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "HGSSE C++ core (bit-packed storage, topology, statistics, scan).";
  bind_info(m);
  bind_bitmatrix(m);
  bind_topology(m);
  bind_stats(m);
  bind_scan(m);        // M1 (CPU); M2 adds CUDA
  bind_calibration(m); // M4
  bind_strata(m);      // M6 (sample-side strata)
  bind_complete_case(m);  // M7.3 (complete-case counting, CPU)
  bind_contrast(m);       // M9 (group contrast)
  bind_tarone(m);         // M12 (full Tarone)
  bind_cuda(m);        // M2/M3 (GPU)
}
