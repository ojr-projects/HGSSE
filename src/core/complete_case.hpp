// Complete-case counting (spec §16.5, M7.3; CPU only).
//
// Data. Besides the value matrix (columns locus * c + channel) the engine receives a presence
// matrix with one column per locus (shared by its c channels): bit m of presence column l is
// 1 iff sample m is observed at locus l. Value bits are 0 wherever the sample is missing
// (v ⊆ p, checked by validate_presence). Both matrices have the same M and word layout (with
// M6 sample strata both are stratum-sorted with the same labels).
//
// Counting. A candidate counts only the samples present at all k of its loci (its complete
// set). For a subset T of the k sites
//   N(T) = popcount(AND_{j in T} v_j AND AND_{j not in T} p_j)
//        = popcount(AND_{j in T} v_j AND P),  P = AND_j p_j   (because v_j ⊆ p_j),
// N(0) = m_complete, and the cell table follows by the usual superset Möbius inversion: 2^k
// AND-popcounts per candidate, none of them reusable across last sites (each depends on the
// last site's presence). The executable definition is hgsse.reference
// (complete_case_table, and_monomials_complete_case).
//
// Informative rule (no third counter): a table is informative iff its total (the complete
// count) is >= the minimum and it is identifiable. Unstratified scans use min_complete
// (default 1); with sample strata each stratum's complete-case table follows the M6 rule
// with min_stratum_size. Uninformative candidates score 0 and are counted in
// n_unidentifiable, so n_evaluated + n_skipped_invalid == topo.count still holds.
#pragma once

#include <cstddef>
#include <cstdint>

#include "core/bitmatrix.hpp"
#include "core/stats.hpp"
#include "core/strata.hpp"

namespace hgsse {

inline constexpr std::int64_t kDefaultMinComplete = 1;

// Throws std::invalid_argument unless presence fits bits: presence.n_cols() * c ==
// bits.n_cols(), equal M (hence equal word layout), padding bits zero and every value bit set
// only where the locus is present (v ⊆ p).
void validate_presence(const BitMatrix& bits, const BitMatrix& presence, std::int64_t c);

// N(T) over words [w0, w1) for value columns v[0..k) and presence columns p[0..k)
// (n has 2^k entries; N(0) = popcount(AND_j p_j)).
void and_monomials_cc(const std::uint64_t* const* v, const std::uint64_t* const* p, int k,
                      std::size_t w0, std::size_t w1, std::int64_t* n);

// Complete-case cell table of columns cols (presence columns cols[j] / c), all samples.
void cell_table_cc(const BitMatrix& bits, const BitMatrix& presence, std::int64_t c,
                   const std::int64_t* cols, int k, std::int64_t* cells);

// Per-stratum complete-case tables, row-major (n_strata, 2^k), over the stratum word ranges
// of stratum-sorted bits / presence. all_strata = false leaves inactive strata
// (SampleStrata::active) as zero rows, as the scan does.
void cell_tables_stratified_cc(const BitMatrix& bits, const BitMatrix& presence,
                               std::int64_t c, const SampleStrata& st,
                               const std::int64_t* cols, int k, std::int64_t* cells,
                               bool all_strata = false);

// Informative: total >= max(1, min_size) and identifiable (the M6 per-stratum rule).
bool table_informative(const std::int64_t* cells, int k, std::int64_t min_size) noexcept;

// Unstratified complete-case scan score: g2 of the table (score g2, histogram value z) if it
// is informative under min_complete, else zeros; *informative receives the flag.
Score cc_score(const std::int64_t* cells, int k, std::int64_t min_complete,
               bool* informative = nullptr);

}  // namespace hgsse
