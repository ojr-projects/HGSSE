# API reference

This reference covers the public Python API of `hgsse` 0.1.0. Docstrings in the source give
further detail. The statistics behind the scores and p-values are explained in
[STATISTICS.md](STATISTICS.md).

```python
import hgsse
hgsse.Dataset, hgsse.Topology, hgsse.scan, hgsse.auto_tune, hgsse.allocate, hgsse.Hits
hgsse.core_available()    # the compiled extension hgsse._core can be imported
hgsse.has_cuda()          # ... and was built with the CUDA backend
hgsse.__version__
```

Submodules: `hgsse.dataset`, `hgsse.topology`, `hgsse.scan`, `hgsse.scan_cuda`,
`hgsse.hits`, `hgsse.strata`, `hgsse.samples`, `hgsse.calibrate`, `hgsse.rescore`,
`hgsse.tuner`, `hgsse.allocator`, `hgsse.synth` and `hgsse.reference` (a slow
pure-NumPy oracle used by the tests). `import hgsse` never requires the compiled extension.
Functions that need it raise `ImportError` with build instructions.

Conventions used throughout:

- **Loci** are `0..L-1` after filtering, and **columns** are `locus * c + channel`.
- **Cell tables** have 2^k entries. Cell index `x` has bit j equal to the value at the j-th
  site of the candidate (sites in locus order).
- **p-values** are `log10 p`.
- **Ranks** are unique 64-bit candidate indices in the canonical enumeration order.

---

## Dataset

### `Dataset.from_numpy`

```python
Dataset.from_numpy(seq, alphabet="binary", reduction="native", min_maf=0.05,
                   missing="error", compact=True, *, classes=None, max_missing=None,
                   auto_k=None, dedup_complements=True) -> Dataset
```

Builds a filtered, reduced and bit-packed sample × locus matrix.

| argument | meaning |
|---|---|
| `seq` | `(M, N)` array of integer codes (indices into the alphabet; anything outside `[0, |Σ|)` is missing), single characters (`S1`/`U1`), or a list of M equal-length strings |
| `alphabet` | `"binary"` (0/1), `"DNA"` (ACGT, case-insensitive, U≡T), `"protein"` (20 amino acids), a list of symbols, or an `Alphabet` |
| `reduction` | `"native"` (binary alphabets only, c = 1), `"major_minor"` (bit 1 = not the locus's major symbol, c = 1), `"R/Y"` / `"S/W"` / `"M/K"` (DNA collapses: bit 1 = Y = {C,T}, W = {A,T}, K = {G,T}), `"physicochemical"` (bit 1 = symbol in class 1 of `classes`), `"onehot"` (one channel per symbol), `"auto"` |
| `min_maf` | a channel is valid iff `min_maf <= freq <= 1 - min_maf` (freq = fraction of samples with bit 1) |
| `missing` | `"error"`, `"major"` (impute the locus's major symbol), `"symbol"` (missing is its own symbol: class 1 under `major_minor`, an extra channel under `onehot`; not allowed for other reductions), `"drop_site"` (loci with missing fraction > `max_missing`, default 0.1, get no valid channel; the rest are imputed), `"complete_case"` (nothing is imputed: each candidate is counted over the samples present at all its loci; see [Complete-case counting](#complete-case-counting-missingcomplete_case)) |
| `max_missing` | `drop_site`: threshold (default 0.1). `complete_case`: optional; loci with missing fraction > `max_missing` get no valid channel (default: keep all) |
| `compact` | `True`: drop loci with no valid channel and renumber; `False`: keep every input site, so locus = input column |
| `classes` | for `physicochemical`: `{symbol: 0 or 1}` covering the alphabet, or an iterable of the class-1 symbols |
| `auto_k` | interaction order used by the `"auto"` rule |
| `dedup_complements` | exact-complement channel de-duplication (default on): of two valid channels of a locus with disjoint symbol sets whose counts sum to the samples present at the locus (bitwise complements, e.g. both one-hot channels of a biallelic site), the one with the higher frequency (tie: the later channel) is made invalid. Their tests are mirrors (same g2, opposite δ), so this removes duplicate tests and mirror hits. Only `col_valid` changes, so `n_evaluated + n_skipped_invalid == topology.count(L, c)` still holds. Generic over reductions; only multi-channel ones (onehot) can trigger it |

**Pre-flight alphabet report.** A binary reduction (`major_minor`, `R/Y`, `S/W`, `M/K`,
`physicochemical`) of an alphabet with more than two symbols issues an
`hgsse.dataset.AlphabetWarning` when more than half of the polymorphic loci carry three or
more symbols with frequency ≥ `min_maf` (binary hits may then be mixtures of minor
symbols). `ds.alphabet_report(min_freq=None) -> AlphabetReport` gives the per-locus numbers:
`n_symbols` (L,) symbols above `min_freq` (default `min_maf`) among the observed samples,
`third_freq` (L,) frequency of the third commonest symbol, `class_share` (L, c, 2) share of
class 0 / class 1 of each channel held by its commonest symbol, `multi_allelic` (L,); and
`n_polymorphic`, `frac_multi_allelic`, `median_third_freq`, `median_class1_share`,
`binary_reduction`, `warn`, `message`, `to_dict()`, `summary()`. `auto_tune` puts
`to_dict()` in its dataset summary. Check binary hits with
[`hgsse.hits.verify`](#verifying-hits-against-the-original-symbols-hgssehitsverify).
`onehot` issues no warning, but it does not avoid the problem: each one-hot channel is
"letter a versus the rest", itself a merge at any site with three or more letters, so k ≥ 3
one-hot hits on multi-letter data with pairwise structure need the same check
(docs/STATISTICS.md, "One-hot channels are merges too";
docs/investigations/onehot_collapse.md).

**Pre-flight duplicate-row line.** `ds.duplicate_report() -> DuplicateReport` (a sibling
of `alphabet_report`: that one reads symbol counts, this one the packed rows) gives the
exact share of samples that are extra copies of another row, identical on every column
(complete-case data: with the same missing entries): `n_samples`, `n_unique`,
`duplicate_fraction` (`1 − n_unique / n_samples`, as
`hgsse.samples.collapse_duplicates(...).duplicate_fraction`), `max_copies`,
`n_rows_with_copies`, `level` (`"ok"`; `"warn"` above 5 %; `"strong"` above 20 %), `warn`,
`message` (names `hgsse.samples.collapse_duplicates`), `to_dict()`, `summary()`. One pass
over the packed matrix through two 64-bit row hashes (`hgsse.dataset.packed_row_hashes`):
O(M · n_cols), about 0.7 s for 2,000 × 200,000. Loci removed by `compact=True` are not
compared. `auto_tune` adds it to the dataset summary and its warning to the notes
(`duplicates=False` skips it). Duplicate rows inflate every order (SELEX raw reads: up to
16,611 three-way Bonferroni hits that mostly vanished after de-duplication).

`reduction="auto"` calls `hgsse.tuner.choose_reduction`:

1. 2-symbol alphabets → `native`.
2. Strictly biallelic data (≥ 99 % of polymorphic sites have at most two symbols present at
   ≥ 1 %) → `major_minor`, which is lossless there.
3. Otherwise `onehot` is kept if the expected smallest cell at the median site,
   `M · f_min^k`, is ≥ 5, where f_min is the frequency of the rarest present symbol.
4. Failing that, `major_minor` if most sites are effectively biallelic, else `onehot` with
   a `PowerWarning`.

**Attributes:**

| attribute | meaning |
|---|---|
| `M`, `L`, `c` | samples, loci, channels per locus |
| `n_cols` | `L * c` |
| `orig_pos` | `int64 (L,)`, input column of each locus |
| `col_valid` | `uint8 (n_cols,)` |
| `col_freq` | `float64 (n_cols,)` |
| `channel_labels` | what bit 1 means, per channel |
| `major` | `int64 (L,)`, major symbol code of each locus, from the observed symbols |
| `missing_frac` | `float64 (L,)` |
| `alphabet`, `reduction` (resolved), `missing`, `min_maf`, `compact`, `n_sites_input` | ingestion settings |
| `bits` | the packed `hgsse._core.BitMatrix` |
| `symbol_counts` | `int64 (L, |Σ|)`, per-locus counts of each real symbol over the observed samples (before imputation) |
| `channel_map` | `uint8 (1 or L, c, S')`, the reduction as a 0/1 map: channel `ch` of locus `l` is 1 for code `s` iff `channel_map[l or 0, ch, s]` (codes `0..|Σ|−1` are the symbols; code `|Σ|`, if present, is missing under `symbol` / `complete_case`). `classes` of `physicochemical` are kept here |
| `n_complement_dropped` | channels invalidated by `dedup_complements` |
| `presence`, `n_present`, `complete_case` | `complete_case` only: packed `BitMatrix` with one column per locus (bit 1 = sample observed; `None` otherwise), `int64 (L,)` observed samples per locus (M otherwise), and a bool flag. `unpack_presence()` returns the dense `(M, L)` copy |
| `words` | read-only `uint64 (n_cols, W64)` view of `bits` |
| `n_valid_cols` | number of valid columns |

**Methods:** `alphabet_report()`, `duplicate_report()` (above). `unpack()` returns a dense `(M, n_cols)` uint8 copy. `column(locus, channel=0)`
returns the column index. `column_label(col)` returns `"<orig_pos>:<label>"`.

`hgsse.dataset.Alphabet(name, symbols, case_insensitive=False, aliases={})` defines a
custom alphabet. `resolve_alphabet(x)` accepts any of the `alphabet=` forms.

### Complete-case counting (`missing="complete_case"`)

```python
ds = hgsse.Dataset.from_numpy(msa, alphabet="protein", reduction="major_minor",
                              missing="complete_case")
res = hgsse.scan(ds, hgsse.Topology.window(3, 30), min_complete=50)
res.hits.m_complete          # per-hit complete-sample counts
```

Missing entries are not imputed. Value bits are 0 where a sample is missing, and
`ds.presence` marks the observed samples per locus (shared by its channels). Symbol
frequencies, `col_freq`, the MAF filter, `major`, the tuner's MAF bins and the twins'
matching use the observed samples of each locus. Every candidate's 2^k table is counted
over its complete set (samples present at all k loci, `m_complete` of them), and g2, δ, z,
exact p and the unidentifiable rule apply to that table. A candidate is a test iff
`m_complete >= min_complete` (default 1) and the table is identifiable; otherwise it scores
0 and counts in `n_unidentifiable`, so `n_evaluated + n_skipped_invalid == topology.count`
still holds. With `strata`, each stratum uses its own complete set and a stratum is
informative iff its complete count is at least `min_stratum_size`.

- Every topology, `native` / binary reductions and `onehot` (no gap channel: missing
  samples are simply absent from the table), k = 2..6, both CPU paths, histograms,
  `local_null`, `max_log10_p_bonf`, `strata`, `twins`, `clump`, Parquet export.
- CPU and metric g2 only. `device="auto"` (default) runs it on the CPU (reason
  `"complete_case is CPU-only"`); an explicit `device="cuda"` raises `NotImplementedError`;
  `null="block_permute"` raises `ValueError` (permuting blocks would carry the presence
  pattern along unpredictably).
- On a dataset without missing entries the results equal those of `missing="error"`.
- Cost: 2^k AND-popcounts per candidate instead of 2^(k−1); measured CPU throughput is
  0.55–0.97 of an ordinary scan.

`hgsse.complete_case` holds the helpers (`is_complete_case`, `annotate_columns`,
`annotate_strata`, `describe`); `hgsse.reference.brute_force_scan_complete_case` and
`brute_force_scan_stratified_complete_case` are the executable definitions. See
[STATISTICS.md](STATISTICS.md#missing-data-and-complete-case-counting) for when it is valid.

---

## Topology

```python
Topology.window(k, W, g_max=None, max_rows=5_000_000)
Topology.split(blocks=(2, 2), inner_w=20, inner_g_max=None, gap_min=1, gap_max=None,
               max_rows=5_000_000)
Topology.dilated(k, W_local, stride, W_far, max_rows=5_000_000)
Topology.from_patterns(patterns, gaps=(), max_rows=5_000_000)
```

(These are also available as module functions `hgsse.topology.window`, etc.)

A topology is 1–3 blocks with total order `k` in [2, 6]. Each block has a **pattern
table**: its rows are the strictly increasing offsets of the block's sites from its anchor
(the first site), sorted lexicographically. Consecutive blocks satisfy
`gap_min <= anchor_b − last_site_{b−1} <= gap_max`.

- `window`: every offset set with last offset ≤ W (span `last − first <= W`). With `g_max`,
  every adjacent gap is ≤ g_max, including the gap from the anchor to the first offset.
- `split`: blocks of sizes `blocks` (2 or 3 blocks). Each block is
  `window(k_b, inner_w, inner_g_max)`, and the same outer gap rule applies between
  consecutive blocks. `gap_max=None` means unbounded.
- `dilated`: one block with offsets drawn from `{1..W_local} ∪ {stride·m ≤ W_far}`.
- `from_patterns`: explicit tables. Each element of `patterns` is a sequence of offset
  tuples (`[()]` for a 1-site block). `gaps` is a list of `(gap_min, gap_max | None)` per
  block boundary.

Building a block with more than `max_rows` pattern rows raises `ValueError`.

**Properties:**

| property | meaning |
|---|---|
| `k`, `n_blocks`, `block_sizes` | order and block structure |
| `patterns` | tuple of read-only `int64 (P_b, k_b − 1)` arrays |
| `gaps` | `((gap_min, gap_max | None), ...)` |
| `native` | the underlying C++ object |

**Methods:**

| method | returns |
|---|---|
| `count(L, c=1)` | exact number of in-bounds candidates; equals `n_evaluated + n_skipped_invalid` of a scan |
| `rank_space_size(L, c=1)` | size of the full rank space, holes included (raises `OverflowError` if ≥ 2⁶³) |
| `radices(L, c=1)` | mixed-radix digit sizes `[L, P_1, G_2, P_2, ..., c**k]` |
| `decode(rank, L, c=1)` | `(loci, columns)`, or `None` for a hole |
| `enumerate(L, c=1, limit=None)` | `(ranks, loci, columns)` arrays of every candidate (small inputs only) |
| `to_reference()` / `from_reference(t)` | conversion to and from `hgsse.reference.Topology` |

---

## Scanning

### `hgsse.scan`

```python
hgsse.scan(ds, topology=None, *, metric=None, top_k=100, min_score=None, histogram=None,
           device="auto", n_threads=None, path="fast", profile=None, local_null=None,
           null=None, n_permutations=5, null_permutations=None, null_seed=0,
           segment_length=None, annotate=True, exact_p=True, strata=None,
           min_stratum_size=None, strata_score="common", strata_tables=False,
           max_log10_p_bonf=None, min_complete=None, contrast=None, min_group_size=None,
           reference=None, tarone="minimal", tarone_alpha=0.05, fwer=None, n_perm=None,
           perm_seed=None, wy_depth=None, prune=True) -> ScanResult
```

Exhaustively scores every candidate of `topology` on dataset `ds`.

| argument | meaning |
|---|---|
| `metric` | `"g2"` (default), `"coinfo"` or `"parity"`; aliases `"interaction_info"` = coinfo and `"walsh_parity"` = parity. Scan scores: g2 = G² (two-sided); coinfo = \|co-information\| in bits; parity = \|Walsh coefficient\| |
| `top_k` | number of hits kept: the `top_k` highest scores (only those `>= min_score` if given), ties broken by ascending rank, sorted by (score desc, rank asc). Deterministic for any thread count and device. `0` keeps none (useful with `histogram=True`). Ranking is by score, not exact p: keep `top_k` ≥ 2 × the number of exact-significant hits you expect, and 10–50 × n for an exact-p top-n list on sparse designs (k ≥ 4, rare alleles, thin strata); annotation warns (`hgsse.hits.TopKBufferWarning`) when a truncated scan's retained hits are more than half exact-Bonferroni significant ([STATISTICS.md](STATISTICS.md#ranking-by-g-and-the-top-k-buffer)) |
| `histogram` | also count every evaluated candidate in a 582-bin histogram (signed z for g2, else the score; see `ScanResult.histogram`). Default `False`, or the profile's setting |
| `device` | `"auto"` (default), `"cpu"` or `"cuda"`; identical hits and counters on both devices, g2 histograms (and so `lambda_gc`, `lambda_q95`, the local null) only to the documented tolerance. See [Device selection](#device-selection-deviceauto) |
| `n_threads` | CPU threads (default all); with `"cuda"`, host threads that rescore GPU survivors |
| `path` | CPU only: `"fast"` (default) or `"simple"` (slow cross-check path); identical results |
| `profile` | a tuner `Profile`, or its dict or JSON form; supplies `topology`, `metric` and `histogram` unless given, and under `device="auto"` the device it was calibrated for (`Profile.device`). Warns if tuned for a different L or c |
| `local_null` | `True`, a `calibrate.StrataSpec` or a dict of its fields: compute the stratified histogram and per-hit local-null columns. g2 only; implies `histogram=True` |
| `null` | `"block_permute"` (split topologies only) runs `calibrate.block_permute_null` with `n_permutations`, `null_seed` and `segment_length`; `null_permutations=R` is shorthand. Adds `efdr` columns |
| `annotate` | `True` (default) returns `Hits`; `False` returns the raw `HitArrays` |
| `exact_p` | compute the exact conditional p-value for each hit (default `True`) |
| `strata` | sample-side strata (opt-in; g2 only; both devices, see GPU specifics): one label per sample, any integer or string array of length M in the dataset's original sample order, or a `hgsse.strata.SampleStrata`. See [Sample strata](#sample-strata-hgssestrata) |
| `min_stratum_size` | strata with fewer samples contribute nothing (default 20; needs `strata`) |
| `strata_score` | `"common"` (default): rank by `g2_common`; `"sum"`: rank by `−log10 p` of `g2_sum ~ χ²_{n_informative}` (`min_score` is then in those units) |
| `strata_tables` | also annotate per-stratum tables and fits (default `False`) |
| `max_log10_p_bonf` | retention by significance: keep hits whose asymptotic Bonferroni `log10 p` is at most this (e.g. `log10(0.05)`), still capped at `top_k` (check `truncated`). Converted to `min_score` by `hgsse.scan.min_score_for_bonferroni` over `topology.count(L, c)`, an upper bound on `n_evaluated`, so the cut is slightly stricter than the `log10_p_bonf` column. g2 only; with `strata`, `"common"` uses χ²₁ and `"sum"` its `−log10 p` score directly. Unadjusted p (not local-null). Exclusive with `min_score` |
| `contrast` | group contrast (opt-in; g2 only; both devices for top-K): one group label per sample (integer, string or boolean array of length M, original order). Every candidate is scored by `g2_contrast`, the LRT of one k-way term shared by all groups against one per group (lower-order terms free per group, or per group × stratum with `strata`; then `strata` are the within-group strata, "contrast within strata"). See [Group contrast](#group-contrast-hgssecontrast) |
| `min_group_size` | contrast: a group with fewer samples raises `ValueError` (default 20; groups are never merged). Without `strata` it is also each group's informative-cell minimum |
| `reference` | contrast: the reference group label (default the first label in sorted order); two groups: `theta_diff = θ_other − θ_reference`, `z_contrast` has its sign |
| `min_complete` | `complete_case` datasets, unstratified: a candidate with fewer complete samples is not a test (scores 0, counted in `n_unidentifiable`). Default 1. With `strata` use `min_stratum_size` instead |
| `tarone` | `"minimal"` (default; only `n_testable`) or `"full"` (M12, opt-in): the scan also bins a lower bound on every testable candidate's smallest attainable exact p (`p_min`) and solves the full-Tarone denominator `n_testable_tarone = min{j ≥ 1 : #{p_min ≤ α/j} ≤ j}`; hits get `log10_p_min` and `log10_p_exact_tarone_bonf`. g2 only, with or without `strata` and `complete_case`; CPU only; not with `contrast`. Every other output is unchanged. See [STATISTICS.md, Full Tarone](STATISTICS.md#full-tarone-tarone-full) |
| `tarone_alpha` | the α at which `n_testable_tarone` is solved (default 0.05; the denominator depends on α, so compare `log10_p_exact_tarone_bonf` with `log10(tarone_alpha)`; `ScanResult.tarone_count(alpha)` re-solves for another α) |
| `fwer` | `None` (default) or `"permutation"` (M19, opt-in, `contrast` only): a Westfall–Young family-wise threshold from `n_perm` re-scans with the group labels permuted (within `strata` when given). Hits get `log10_p_wy`; `ScanResult.wy` holds the run and `ScanResult.wy_threshold(alpha)` the threshold. Every other output is unchanged. See [Permutation threshold](#permutation-threshold-fwerpermutation) |
| `n_perm` | `fwer="permutation"`: number of permutations (default 1000). Costs about one scan (plus the exact p of `wy_depth` hits) per permutation |
| `perm_seed` | `fwer="permutation"`: non-negative integer seed (default 0); permutation b uses its own stream `SeedSequence(perm_seed).spawn(n_perm)[b]`, so results do not depend on threads or device |
| `wy_depth` | `fwer="permutation"`: candidates per permutation (best `g2_contrast` first) whose statistic enters the family minimum (default 50); the observed scan uses the same screen, so hits ranked at or beyond it get `log10_p_wy` = NaN |
| `prune` | enumeration pruning (M18; default `True`; CPU fast path, metric g2). A candidate whose partial tuple (its first j sites, at any depth) has a table with an empty cell, or (k ≥ 3) one of whose column pairs has an empty 2×2 cell, is provably untestable (with `strata`: in every counted stratum; with `contrast`: in all groups but at most one; with complete-case data: over the complete set, or below the complete minimum), so its table is not counted. Such candidates are still counted in `n_evaluated` and `n_unidentifiable`, binned at z = 0 in the histograms (also the `local_null` strata) and offered to the top-K with score 0 exactly as before: **every output is bit-identical to `prune=False`**; only the time and `extra["n_pruned"]` change. Where the checks would cost more than they save (dense data) the engine skips them for a while (a per-thread cost rule), so dense scans are not slower. Not applied with `path="simple"`, metrics other than g2, or more than 64 counted sample strata. Accepted and ignored on the GPU (no pruning there; `n_pruned` 0). See [STATISTICS.md](STATISTICS.md#enumeration-pruning-m18) |

**Errors:**

- `ValueError` for an unknown metric or device, a missing topology, `local_null` with a
  metric other than g2, `max_log10_p_bonf` with coinfo / parity or together with
  `min_score`, or `null="block_permute"` on a single-block topology; `strata` with
  a metric other than g2, labels of the wrong length or with missing values, more than
  1024 strata, or `min_stratum_size` / `strata_score` without `strata`.
- For `complete_case` datasets: `NotImplementedError` with an explicit `device="cuda"`
  (`"auto"` runs on the CPU); `ValueError`
  for a metric other than g2, `null="block_permute"`, or `min_complete` together with
  `strata`. `min_complete` on any other dataset is a `ValueError`.
- With `contrast`: `ValueError` for a metric other than g2, fewer than two groups, a group
  below `min_group_size`, labels of the wrong length or with missing values, `strata_score`,
  `min_stratum_size` without `strata`, no stratum containing every group, more than 1024
  group × stratum cells, a histogram with more than two groups, or `min_group_size` /
  `reference` without `contrast`; `NotImplementedError` for `local_null`,
  `null="block_permute"`, a histogram with an explicit `device="cuda"`,
  `ScanResult.twins()` / `Hits.twins()`.
- With `fwer="permutation"`: `ValueError` without `contrast` (nothing is exchangeable under
  the plain g2 null; use `tarone="full"`), for a non-positive `n_perm` / `wy_depth`, a
  negative or non-integer `perm_seed`, an unknown `fwer` value, or `n_perm` / `perm_seed` /
  `wy_depth` without `fwer="permutation"`; every `contrast` error applies (e.g.
  `tarone="full"`).
- With `tarone="full"`: `ValueError` for a metric other than g2, `contrast`, or
  `tarone_alpha` outside (0, 1) (also checked for the default mode); `NotImplementedError`
  with an explicit `device="cuda"` (`"auto"` runs on the CPU). An unknown `tarone` value
  is a `ValueError`.
- `OverflowError` for rank spaces ≥ 2⁶³.
- `NotImplementedError` for `device="cuda"` when the extension was built without CUDA.
- `RuntimeError` if no CUDA device is present.

**GPU specifics.** `device="cuda"` returns the same ranks, loci, columns, bit-identical
scores, `n_evaluated` and `n_skipped_invalid` as the CPU. One byproduct is approximate,
because it comes from float32 values: the g2 histogram (and hence `lambda_gc`,
`lambda_q95` and the stratum histograms of `local_null`) can differ from the CPU's when a
candidate's z lies within about 10⁻⁴ of a bin edge (measured |Δz| − 10⁻⁶|z| ≤ 3·10⁻⁶ for
M ≤ 5000 and ≤ 3·10⁻⁵ at M = 10⁶, including near-degenerate tables). The coinfo and parity
histograms, `n_unidentifiable` and `truncated` are exact. The GPU supports at most 31 span edges in `local_null`. The bit matrix
must fit in device memory, and L and M must be below 2³⁰.

With `strata` (sample strata) the GPU returns the same hits, `n_evaluated`,
`n_skipped_invalid` and `n_unidentifiable` (no informative stratum) for both
`strata_score` rules; the histogram value, the signed common z, is solved on the device in
float32 to the same tolerance (measured |Δz| − 10⁻⁶|z| ≤ 1.1·10⁻⁶ on adversarial
per-stratum tables, including infinite θ̂ and strata separated in opposite directions).
Top-K scans take any number of strata. A scan with a histogram (or `local_null`) and more
than 64 counted strata runs on the CPU engine (`path` starts with `"cpu-fallback"`, with a
`UserWarning`). `null="block_permute"` replicates run on the CPU. Throughput falls with the
number of strata (per-stratum bounds and, with a histogram, a nested solve per candidate);
see bench/RESULTS.md.

### Device selection (`device="auto"`)

`device="auto"` (the default of `scan`, `scan_bits`, `auto_tune` and `structure_report`)
resolves to `"cpu"` or `"cuda"` with `hgsse.scan.select_device`:

1. CUDA not usable (`hgsse.scan_cuda.cuda_usable()` false: built without CUDA or no
   device) → CPU, reason `"cuda unavailable"`. Without CUDA everything behaves as before.
2. A combination the GPU does not run (the capability table below) → CPU with that reason
   (e.g. `"complete_case is CPU-only"`). If the GPU would otherwise have been chosen, one
   line is issued as a `hgsse.scan.DeviceFallbackWarning` (silence with
   `warnings.simplefilter("ignore", hgsse.scan.DeviceFallbackWarning)`).
3. A tuned profile's device (`Profile.device`) → that device, reason
   `"profile device (cuda)"`.
4. Otherwise the GPU iff it is expected to be faster (`gpu_expected_faster`): from the
   tuner's cached throughput when both devices have been measured for the mode
   (unstratified; `hgsse.tuner.throughput`), with 15 ms of fixed GPU cost added; else the
   size rule `hgsse.scan.AUTO_GPU_MIN_CANDIDATES` on `topology.count(L, c)`: ≥ 10⁷
   candidates (top-K, k = 2), 4·10⁶ (top-K, k ≥ 3), 1.5·10⁶ (histogram or `local_null`),
   1.5·10⁶·4/max(S, 4) (sample strata, top-K, S counted strata), 2·10⁵ (sample strata with
   a histogram). Reasons `"large scan (...)"`, `"scan too small for GPU (...)"` or
   `"cached throughput: ..."`. The rule and its measurements (RTX 4070 vs 24 threads; the
   crossover is in the candidate count and nearly independent of M = 256–4096) are in
   bench/RESULTS.md (`bench/bench_auto_device.py`).

An explicit `"cpu"` / `"cuda"` is used as given (reason `"requested"`); an explicit
`"cuda"` still raises for CPU-only combinations (no silent fallback).

`hgsse.scan.device_capabilities()` returns the table (`{feature: {"cpu", "cuda", "note"}}`,
values `True`, `False` or `"limited"`):

| feature | CPU | CUDA | note |
|---|---|---|---|
| `metric=g2` / `coinfo` / `parity` | yes | yes | identical hits and counters (coinfo / parity histograms identical too) |
| `histogram` | yes | yes | g2 bins approximate on the GPU (~10⁻⁴ of a bin edge) |
| `local_null` | yes | limited | at most 31 span edges on the GPU (more: CPU) |
| `sample_strata`, `strata_score` | yes | yes | top-K with any number of strata, both scores |
| `sample_strata+histogram` | yes | limited | at most 64 counted strata on the GPU; `"auto"` runs larger ones on the CPU (explicit `"cuda"` falls back internally: `device == "cpu"`, warning, reason recorded) |
| `contrast` | yes | yes | top-K / `min_score`; the GPU screens with a certified upper bound on `g2_contrast` itself (M9c: primal bound on `g2_het` over all cells minus dual lower bounds on each group's `g2_het`) and the host rescores the survivors exactly in descending bound order, stopping once no remaining bound can enter the top-K: identical hits and counters |
| `contrast+histogram` | limited | no | two groups only (signed `z_contrast`); explicit `"cuda"` raises `NotImplementedError`, `"auto"` runs on the CPU |
| `contrast+complete_case` | yes | no | as `complete_case` |
| `complete_case` | yes | no | explicit `"cuda"` raises `NotImplementedError` |
| `null=block_permute` | yes | no | the replicates always run on the CPU; the observed scan follows the device |
| `path='simple'` | yes | no | CPU cross-check path (the GPU ignores `path`) |
| `g2_bound_skip=False` | yes | no | `scan_bits` CPU option (ignored by the GPU) |
| `tarone='full'` | yes | no | M12 full-Tarone count; explicit `"cuda"` raises `NotImplementedError`, `"auto"` runs on the CPU (reason `"tarone='full' is CPU-only"`); not with `contrast` |

The device used is `ScanResult.device`, the argument `ScanResult.device_requested` and the
reason `ScanResult.device_reason`; all three are in `Hits.meta` and the Parquet metadata.
Results under `"auto"` are those of the device it reports.

### `ScanResult`

| field | meaning |
|---|---|
| `hits` | `Hits` (annotated) or `HitArrays` |
| `n_evaluated` | valid candidates scored; the multiple-testing count |
| `n_skipped_invalid` | in-bounds candidates touching an invalid column |
| `n_candidates` | property: the sum of the two |
| `n_unidentifiable` | property: evaluated g2 candidates with a zero cell of each sign (g2 = 0 by convention); with `strata`, candidates with no informative stratum. Counted in every g2 scan on both devices (0 for coinfo / parity) |
| `n_testable` | property: `n_evaluated − n_unidentifiable`, the candidates that can reject (Bonferroni count of `log10_p_exact_testable_bonf`) |
| `n_testable_tarone` | property, `tarone="full"` only (else `None`): the full-Tarone denominator at `extra["tarone"]["alpha"]`, at most `n_testable` |
| `truncated` | more candidates qualified (score ≥ `min_score`, if set) than the `top_k` kept. Exact and identical on both devices (the engine keeps `top_k + 1` and the last is dropped). `None` from `scan_bits_cuda` called directly |
| `histogram` | `int64 (582,)` or `None`, ascending in v. Bin 0: v ≤ −65536; bins 1–50: negative tail; bins 51–530: `−12 + 0.05 i <= v < −12 + 0.05 (i+1)` (bin `51+i`); bins 531–580: positive tail; bin 581: v ≥ 65536. Tail edges in \|v\|: 12, 14, 16, 20, 24, 28, 32, 40, …, 57344, 65536 (`n·2^p`, n = 4..7). `hgsse.scan.HIST_EDGES` gives the 581 inner edges (negative tail bins are closed on the right) |
| `lambda_gc` | property: `median(g2)/0.4549` from the histogram, excluding unidentifiable tables; `None` without a g2 histogram; NaN if every table is unidentifiable |
| `lambda_q95` | property: `Q95(g2)/3.841` from the histogram, same exclusions (the local null's default quantile; reads near 1 on calibrated nulls where sparse tables inflate the median) |
| `lambda_gc_censored`, `lambda_q95_censored` | properties: the quantile lies in the overflow bin (\|z\| ≥ 65536), so the lambda is only a lower bound; `None` without a g2 histogram |
| `metric`, `k`, `topology`, `path`, `n_threads` | settings used |
| `device`, `device_requested`, `device_reason` | device the scan ran on (`"cpu"` / `"cuda"`), the `device=` argument, and why (see [Device selection](#device-selection-deviceauto)) |
| `seconds` | engine wall time |
| `wall_seconds` | including the Python call, without annotation |
| `local_null` | `calibrate.LocalNull` or `None` |
| `permutation_null` | `calibrate.PermutationNull` or `None` |
| `dataset` | the scanned `Dataset` (set by `scan`; used by `twins()`) |
| `wy` | `hgsse.permutation.WYResult` with `fwer="permutation"`, else `None` (see [Permutation threshold](#permutation-threshold-fwerpermutation)) |
| `extra` | dict, see below |

`extra` keys:

- `n_unidentifiable`: as the property (every g2 scan since M7.1; before, only with a
  histogram).
- `sample_strata`, `strata_score`: with `strata` (the `SampleStrata` used and the rule);
  with `contrast` the `hgsse.contrast.ContrastStrata` and `"contrast"`
  (`n_unidentifiable` then counts untestable candidates: fewer than two informative
  groups).
- `n_bound_skipped`: CPU only; candidates whose full g2 solve was skipped because a bound
  proved they could not enter the top-K. This never changes results.
- `n_pruned` (M18): candidates whose table was not counted because enumeration pruning
  proved them untestable (`prune=True`, the default; all of them are in
  `n_unidentifiable`). 0 with `prune=False`, `path="simple"`, metrics other than g2, more
  than 64 counted strata and on the GPU. Not deterministic: per thread, a cost rule
  chooses for each run of placement groups whether checking pays (on dense data it
  usually does not), so it varies between runs and thread counts; no other output does.
- `strat_histogram` and `strat_unidentifiable`: with `local_null`.
- `tarone` (`tarone="full"` only): `alpha`, `n_testable_tarone` (j), `n_tarone_family`
  (candidates counted at α/j, ≤ j), `histogram` (`int64 (5001,)`: bin 0 = certainly
  testable or `log10 p_min < −50`; bin `1 + i` = `[−50 + 0.01 i, −50 + 0.01 (i+1))`, after a
  10⁻⁶-decade margin; unidentifiable candidates are not counted), `n_counted`, `n_certain`
  (proved `p_min ≤ α / C` without enumeration), `n_exact`, `n_bound` (lower bounds: support
  > 2²⁰ points, or a stratified normaliser bounded), `bins` (`lo`, `width`, `margin`).
- GPU only: `cuda_stats` (survivors, launches, overflows, kernel and rescore seconds,
  device name; contrast scans also `n_rescore_skipped`, the survivors the host did not
  rescore because their certified bound could not enter the top-K, M9c),
  `histogram_exact` and `histogram_fraction`.

**Methods:** `wy_threshold(alpha=0.05)` (`fwer="permutation"` scans; `ValueError`
otherwise): the log10 threshold t with `statistic ≤ t` ⇔ `log10_p_wy ≤ log10 alpha`, from the
stored permutation minima (no re-scan). `tarone_count(alpha)` (`tarone="full"` scans) re-solves the full-Tarone
denominator from the histogram for another α and returns `{"alpha", "n_testable_tarone",
"n_tarone_family"}` (valid for any α; below the scan's `tarone_alpha` possibly conservative,
since the certainly-testable shortcut used that α). `hgsse.scan.tarone_solve(histogram,
alpha) -> (j, family)` is the same solve on a stored histogram (e.g. from `Hits.meta`).
`to_arrow()`, `to_parquet(path, **kw)` and `to_pandas()` delegate to the
annotated hits. `twins(n_twins=8, *, ds=None, **kw)` draws the matched local background
of the hits (see [`twin_background`](#matched-local-background-twin_background)), adds the
twin columns to the hits and returns the `TwinResult`. It always warns that the hits are
selected (see below). After a scan with sample strata the twins are scored with the scan's
stratified statistic (`strata=False` for unstratified twins). `rescore(fn, *, ds=None,
**kw)` is the two-stage hook ([`hgsse.rescore`](#two-stage-hook-hgsserescore)).

### `hgsse.scan.scan_bits` and `hgsse.scan_cuda`

`scan_bits(bits, c, col_valid, topology, *, metric="g2", top_k=100, min_score=None,
histogram=False, device="auto", n_threads=None, path="fast", g2_bound_skip=True, strata=None,
sample_strata=None, strata_score="common", presence=None, min_complete=None,
tarone="minimal", tarone_alpha=0.05, prune=True)`
scans a packed `BitMatrix` directly and returns raw `HitArrays`. `strata` is the dict
returned by `StrataSpec.resolve(ds)` (site-side local null); `sample_strata` is a built
`hgsse.strata.SampleStrata` (sample-side strata; its stratum-sorted copy of the bits is
scanned). `presence` is a complete-case presence `BitMatrix` (`ds.presence`; with
`sample_strata` it is stratum-sorted internally). `truncated` and `n_unidentifiable` are set
as for `scan`.
`hgsse.scan.min_score_for_bonferroni(max_log10_p_bonf, n_tests, *, metric="g2",
strata_score=None)` is the conversion `scan(max_log10_p_bonf=...)` uses.

`hgsse.scan_cuda.scan_bits_cuda(...)` and `scan_cuda(ds, topology, **kw)` expose
GPU-specific options:

| option | meaning |
|---|---|
| `device_id` | CUDA device ordinal |
| `block_threads` | threads per block (32–256) |
| `capacity` | survivor buffer entries |
| `margin` | relative screen margin |
| `initial_batch`, `target_launch_seconds` | launch sizing |
| `variant` | kernel organisation, for benchmarking |
| `debug_verify`, `debug_screen_all`, `debug_rows` | checks of every survivor against the CPU |

None of these options changes the results. `cuda_usable()` and `cuda_device_count()` report
availability.

---

## Hits

`hgsse.Hits` (from `hgsse.hits.annotate`) extends `HitArrays`. The base arrays are `rank`
`(n,)`, `loci` `(n, k)`, `columns` `(n, k)` and `score` `(n,)`. Annotation columns are
attributes (`hits.g2`) and items (`hits["g2"]`). `hits.column_names` lists them all, and
`len(hits)` is the number of hits.

| column | shape | meaning |
|---|---|---|
| `table` | (n, 2^k) | cell counts |
| `g2`, `delta`, `z` | (n,) | G², δ\* (samples), sign(δ\*)·√G² |
| `unidentifiable` | (n,) bool | a zero cell of each sign (g2 = 0 by convention) |
| `coinfo`, `parity` | (n,) | co-information (bits, signed), Walsh coefficient (signed) |
| `log10_p`, `log10_p_exact` | (n,) | asymptotic χ²₁ and exact conditional p (NaN if `exact_p=False`) |
| `log10_p_bonf`, `log10_p_exact_bonf` | (n,) | Bonferroni over `n_evaluated` |
| `log10_p_exact_testable_bonf` | (n,) | exact p, Bonferroni over `n_testable` (unidentifiable tables cannot reject) |
| `log10_p_min` | (n,) | `tarone="full"` only: log10 of the smallest exact p the hit's (k−1)-margins allow (exact unstratified; with `strata` the endpoint lower bound, see STATISTICS.md) |
| `log10_p_exact_tarone_bonf` | (n,) | `tarone="full"` only: exact p times `n_testable_tarone`; significant when ≤ `log10(tarone_alpha)` (valid at that α only) |
| `log10_q_bh`, `bh_exact` | (n,) | BH over `n_evaluated` from the retained tail; `bh_exact` marks exact values (others are upper bounds) |
| `orig_pos`, `channel`, `label` | (n, k) | input column, channel and `"orig_pos:label"` per site |
| `log10_p_gc` | (n,) | genomic-control adjusted p (with a g2 histogram) |
| `stratum_region`, `stratum_maf_bin`, `stratum_span_bin`, `stratum_level`, `stratum_n`, `lambda_local`, `lambda_local_censored`, `log10_p_local`, `log10_p_local_bonf` | (n,) | local null; `stratum_level` 0–3 = region×MAF×span, MAF×span, MAF, global; `lambda_local` is unclamped (p-values use max(λ, 1) unless `allow_deflation`); `lambda_local_censored` marks lower bounds |
| `efdr`, `efdr_censored`, `efdr_null_mean` | (n,) | permutation null |
| `twin_n`, `twin_shortfall`, `twin_widen_level`, `twin_used`, `twin_mean`, `twin_median`, `twin_sd`, `twin_contrast`, `twin_ratio`, `twin_rank`, `twin_emp_p`, `twin_lambda`, `log10_p_twin_f` | (n,) | per-hit matched twins (after `twins()`) |
| `twin_score`, `twin_g2`, `twin_z`, `twin_shift` | (n, n_twins) or (n, n_twins·blocks) | per-twin values (NaN or 0 where there is no twin) |
| `twin_columns` | (n, n_twins·k) | twin columns, −1 where there is no twin |
| `lambda_twin`, `log10_p_twin`, `log10_p_twin_bonf` | (n,) | pooled-twin λ (q = 0.95), χ²₁ p at g2/λ, and its Bonferroni |
| `m_complete` | (n,) | `complete_case` only: samples present at all k loci (the table total) |
| `strata_m_complete` | (n, n_strata) | `complete_case` with `strata_tables=True`: complete samples per stratum |

**`hits.meta`** is a JSON-safe dict with these keys:

- `format` (`"hgsse.hits/1"`), `metric`, `k`, `n_hits`, `n_evaluated`,
  `n_skipped_invalid`, `n_candidates`;
- `topology` (builder, parameters, block sizes, gaps, pattern rows);
- `device` (used), `device_requested`, `device_reason`, `path`, `n_threads`, `seconds`;
- `lambda_gc`, `lambda_gc_censored`, `lambda_q95`, `lambda_q95_censored` and `histogram`
  (582 counts, or null);
- `n_unidentifiable`, `n_testable`, `truncated`;
- `tarone="full"` only: `tarone` (as `extra["tarone"]`, histogram stored sparsely as
  `histogram_bins` / `histogram_counts` / `histogram_size`) and `multiple_testing` gains
  `n_testable_tarone`, `tarone_alpha`;
- `dataset` (M, L, c, alphabet, reduction, missing policy, MAF median, missing rate, ...);
- `versions`, `multiple_testing`, `scan_args`;
- `local_null` and `permutation_null` when used;
- `twins` (the `TwinResult.to_dict()` summary) after `twins()`;
- `complete_case` (`min_complete`, `n_present` quantiles, ...) for `complete_case` datasets;
- `verify` (summary) after `verify()`.

**`TopKBufferWarning`** (`hgsse.hits.TopKBufferWarning`, a `UserWarning`): `annotate`
issues one when the scan was `truncated` and more than half (`hgsse.hits.TOPK_BUFFER_SHARE`
= 0.5) of the retained hits have `log10_p_exact_testable_bonf ≤ log10(0.05)`. The scan
ranks by score and the exact p is not monotone in it, so such a retained set may be cutting
into the significant set: re-run with `top_k` at least twice the number of significant hits
wanted (rule and audit numbers under `top_k` above). Nothing is changed in the hits.

**Export:**

- `to_arrow()` returns a `pyarrow.Table`. Per-site and per-cell columns become list
  columns, and `meta` is stored as JSON in the schema metadata under key `b"hgsse"`.
- `to_parquet(path, **kw)` writes the same table to Parquet.
- `to_pandas()` needs pandas; `df.attrs["hgsse"]` holds `meta`.
- `hgsse.hits.read_parquet(path)` returns `(table, meta)`.

`hits.twins(ds, n_twins=8, **kw)` is the same as `ScanResult.twins`, with `blocks` taken
from the topology in `meta` and the scan's sample strata inherited.
`hits.rescore(ds, fn, **kw)` adds rescored columns (two-stage hook, `hgsse.rescore`).
`hits.verify(seq, ds, **kw)` is `hgsse.hits.verify(hits, seq, ds, **kw)` (below).

### Verifying hits against the original symbols (`hgsse.hits.verify`)

```python
hgsse.hits.verify(hits, seq, ds, *, n_boot=200, seed=0, min_freq=None, alpha=0.05,
                  max_omnibus_cells=50000, n_omnibus=None, add_columns=True,
                  omnibus_min_mean=10.0) -> dict
```

`seq` is the array `ds` was built from (no symbol codes are stored). Each hit's columns are
recomputed from `seq` with the dataset's alphabet, missing policy and `channel_map` and
compared with the packed bits (`ValueError` on a mismatch, i.e. a wrong `seq`).

- **Primary — dominant-pair sub-table.** At each site the channel splits the symbols into
  class 0 and class 1; the commonest symbol of each class is kept (`dp_symbols`,
  `"class0|class1"`), samples with any other symbol (or missing) at any of the k sites are
  dropped, and the k-way term of the remaining 2^k table is tested: `dp_g2`, `dp_z`,
  `dp_log10_p` (χ²₁), `dp_log10_p_exact` (exact conditional), `dp_table`, `dp_m` (samples
  kept), `dp_frac_kept` (of M), `dp_confirmed` (`dp_log10_p_exact ≤ log10(alpha / n_hits)`).
  A collapse artefact (a mixture of minor symbols) has a null sub-table; an allele-specific
  interaction of the dominant symbols keeps it. The sub-table shares samples with the hit's
  table, so this is a specificity check, not an independent replication.
- **Omnibus — the k-way term on the letters (M17).** Each site keeps its letters with
  frequency ≥ `min_freq` (default `ds.min_maf`; the dominant pair always). Rarer letters are
  then dropped, rarest first (the dominant pair never), until the kept table's mean cell is
  expected to hold `omnibus_min_mean` samples (default 10) under independence
  (m · ∏_j F_j / d_j, F_j the kept share and d_j the kept letters at site j;
  `omnibus_min_mean=0` turns it off). Kept letters: `omnibus_symbols` (n, k), comma-separated. Samples carrying any other
  letter at any of the k sites are **dropped, not merged** (`omnibus_dropped`; `omnibus_m`
  samples kept), and the
  d₁ × … × d_k table of the kept letters is tested for "no k-way term": G² of the
  no-k-way log-linear model (every (k−1)-way margin fixed, IPF fit, at most 500 sweeps;
  `omnibus_g2`, `omnibus_converged`) against the saturated table.
  - `omnibus_df`: ∏(d_j − 1) less the parameters lost to zero fitted cells (cells with a
    positive fit minus the rank of the margin design on them); NaN when that design is too
    large to rank.
  - `omnibus_log10_p`: χ² p at `omnibus_df`. `omnibus_chi2_doubtful` (bool): smallest
    fitted cell (`omnibus_min_expected`) < 1, more than 20 % of fitted cells < 5, zero
    fitted cells, or no IPF convergence. Read the bootstrap p for flagged rows.
  - `omnibus_log10_p_boot`: parametric bootstrap from `n_boot` tables drawn from the fitted
    model (floor `log10(1/(n_boot+1))`; NaN with `n_boot=0`). Replicates are compared by
    G² when no table has zero fitted cells, otherwise by their χ² tail at their own
    zero-adjusted df; NaN when a replicate's design is too large to rank (about 10⁶
    entries; large sparse k = 4 tables), and then the flagged χ² p is the only one.
  - `omnibus_cells` (cells of the kept table), `omnibus_status`: `"ok"`, `"skipped"`
    (beyond the first `n_omnibus` hits), `"too_large"` (more than `max_omnibus_cells`
    cells) or `"unavailable"` (a site left with fewer than two letters: no test without
    merging). The numeric columns are NaN unless `"ok"`.

  **Renamed in M17.** The M7.4 omnibus summed the rare letters into one "other" class; that
  merge recreates the one-hot artefact (docs/investigations/onehot_collapse.md), and the
  M7.4 omnibus rejected 40 of 40 pairwise-only 20-letter models. Because the table changed,
  the columns were renamed: `omni_g2` → `omnibus_g2`, `omni_log10_p_boot` →
  `omnibus_log10_p_boot`, `omni_m` → `omnibus_m` (now the samples kept, no longer all
  samples without missing entries), `omni_cells` → `omnibus_cells`. On binary sites nothing
  is merged or dropped and the values are identical to M7.4.

  Both verify tests reuse the samples that selected the hit. A hit chosen as the strongest
  of many channel tuples by chance carries that selected noise into its tables, so on such
  hits both tests reject more often than nominal (docs/investigations/onehot_collapse.md,
  "Fix"); only a held-out sample removes this.
- `verify_table`: the binary table recomputed from `seq` (complete-case data: over the
  complete samples); equals `hits.table` for unstratified hits.

Missing entries are excluded from both tables (under `missing="symbol"` missing is a
symbol). Sample strata are ignored (pooled tables). With `add_columns` the columns are
added to `hits` (exported to Arrow / Parquet) and a summary to `meta["verify"]`; the
columns are also returned as a dict (with `"summary"`).
`hgsse.hits.loglinear_no_kway_g2(table, *, n_boot=200, seed=0) -> (G², p_boot)` is the
no-k-way G² with a parametric-bootstrap p on any k-dimensional table (G² comparison, no df
adjustment). Pass it a table of letters: summing letters into a class first reintroduces
the merge artefact.

**`verify` is the standard follow-up for k ≥ 3 hits on multi-letter data.** Every binary
channel of a site with three or more letters is a merge, one-hot included, so such hits
arise from pairwise structure alone (docs/STATISTICS.md, "One-hot channels are merges
too"). The dominant-pair test and the M17 omnibus are both null on pairwise-only data.
`scan()` does not run `verify`; call it on the hit list.

### Clumping LD echoes (`Hits.clump`, `hgsse.hits.clump`)

`hits.clump(distance, mask=None) -> Clumps` groups echoes of stronger hits. Hits are visited
greedily by (score desc, rank asc), the scan's own order. A hit is an **echo** when each of
its k sites is within `distance` **loci** of the corresponding site (same position in the
sorted tuple) of a stronger **index** hit, and it joins the strongest such index hit's
clump; otherwise it starts a new clump. Echoes never extend a clump (no chaining). The
distance is in loci (`hits.loci`), not columns, so all channels of a one-hot locus are 0
apart, and multi-block tuples are compared site by site. `mask` (bool, one per hit)
restricts clumping to a subset, such as the Bonferroni hits. Added columns (exported to
Arrow / Parquet):

| column | shape | meaning |
|---|---|---|
| `clump_index` | (n,) bool | the hit is an index hit |
| `clump_id` | (n,) int64 | clump number, 0.. by index-hit strength (−1 outside `mask`) |
| `clump_index_row`, `clump_index_rank` | (n,) int64 | row in this table and candidate rank of the hit's index hit (−1 outside `mask`) |
| `clump_size` | (n,) int64 | hits in the hit's clump (0 outside `mask`) |

`meta["clump"]` holds `distance`, `n_index`, `n_echo`, `max_clump_size` and the rule.
`hgsse.hits.clump(loci, distance, *, score=None, rank=None) -> Clumps` does the same on plain
arrays (`loci` (n, k); without `score` the input order is the strength order). `Clumps` has
`is_index`, `index_of` (position of the index hit), `clump_id`, `clump_size`, `distance`,
`n_index`, `n_echo`, `index_positions` and `summary()`. Clumping is by index distance
only: it does not look at LD, so choose `distance` from the LD decay of the data (the
validation scripts use 5 loci within LD windows and 100 loci for tails).

`hgsse.hits.annotate(res, ds=None, *, exact=True, local_null=None, permutation_null=None,
gc_clamp=True, n_threads=None, scan_args=None, bits=None, strata_tables=False)` annotates a
raw result. Without `ds`, pass `bits=`; the dataset-dependent columns are then omitted.

**With sample strata** the generic columns refer to the stratified test, so filters written
for unstratified output select on it: `g2` = `g2_common`, `z` = sign(θ̂)·√g2_common,
`unidentifiable` = no informative stratum, `log10_p` = χ²₁ of `g2_common`,
`log10_p_exact` = stratified exact p, and Bonferroni / BH on these. There is no `delta`
column. Added columns:

| column | shape | meaning |
|---|---|---|
| `g2_common`, `theta` | (n,) | common-effect statistic and θ̂ (k-way log contrast; ±inf under separation in every informative stratum) |
| `g2_sum`, `g2_het`, `n_informative` | (n,) | summed per-stratum G², heterogeneity, informative strata |
| `log10_p_sum`, `log10_p_het` | (n,) | χ²_{n_inf} of `g2_sum`, χ²_{n_inf−1} of `g2_het` |
| `g2_pooled`, `delta_pooled`, `z_pooled`, `log10_p_pooled` | (n,) | unstratified statistics of the pooled table (`table`, `coinfo`, `parity` are pooled too) |
| `strata_table` | (n, S, 2^k) | per-stratum tables (`strata_tables=True`; flattened per row in Arrow) |
| `strata_g2`, `strata_delta_null`, `strata_delta_common`, `strata_informative` | (n, S) | per-stratum G², δ_h(0), δ_h(θ̂), informative flag (`strata_tables=True`) |
| `z_score` | (n,) | M11 conditional score of the common effect, `Σ_h E_h[u] / sqrt(Σ_h Var_h[u])` under each informative stratum's exact conditional null (= (t_obs − E t)/sd t for t = Σ_x s_x c_x; sign of θ̂; 0 without informative strata) |
| `log10_p_score` | (n,) | its two-sided normal log10 p, `log10 2Φ(−\|z\|)`; **NaN with fewer than 3 informative strata** (not calibrated there: read `log10_p_exact`), 0 without informative strata |
| `mfc` | (n,) | mean over informative strata of the smallest fitted null cell `min_x (c^h_x − δ_h(0) s_x)` (each stratum's own no-k-way fit) |
| `sparse_strata` | (n,) bool | k ≥ 3, at least one informative stratum and `mfc` < 3: the χ²₁ `log10_p` (and its Bonferroni / BH columns) is anti-conservative for this hit; read `log10_p_exact` (valid at any size); `log10_p_score` is near nominal at 5 % but anti-conservative at small p (10⁻⁴: up to 15–20× with few informative strata), so it is a diagnostic, not a p to correct |

`meta["sample_strata"]` records `names`, `sizes`, `min_stratum_size`, `n_counted`,
`score`, `n_unidentifiable` and (M11) `n_sparse_strata`, `sparse_strata_rule` and
`exact_methods` (how many hits' exact p were computed in closed form / by the convolution /
by the tilted computation; None with `exact=False`). When at least 10 % of the retained hits
have `sparse_strata`, annotation emits **one** `hgsse.strata.StrataWarning` naming the count
and the columns to read (not one per hit). Thresholds: `hgsse.strata.SPARSE_MFC` (3),
`SPARSE_MIN_K` (3), `SCORE_MIN_INFORMATIVE` (3), `SPARSE_WARN_FRACTION` (0.10).

**Cost of the stratified exact p** (`exact=True`, the default). Up to about 10⁶ predicted
convolution pair terms (the product of the running and the next stratum's support sizes,
summed) it is the M6 log-space convolution (O(support²): at most about 10 ms per hit); above
that, the tilted computation of docs/STATISTICS.md ("Exact stratified p: tilted
computation"), which agrees with the convolution to < 10⁻¹² in log10 p and costs ≤ 25 ms
per hit at M = 10⁶ (k = 2, 100 strata, balanced alleles; 1–10 ms in most designs). Before M11
a hit with common alleles at M = 10⁵ took seconds and at M = 10⁶ minutes.

With `contrast` (group contrast) the generic columns refer to the contrast test and the
contrast columns are added; see [Group contrast](#group-contrast-hgssecontrast).

---

## Sample strata (`hgsse.strata`)

`SampleStrata.from_labels(labels, bits=None, *, M=None, min_stratum_size=20,
n_threads=None)` encodes labels (`encode_labels`: sorted unique values → codes; integer,
boolean, string or integral float labels; None / NaN rejected; at most 1024 strata) and,
given `bits`, builds the stratum-sorted copy (`native`, a `_core.StratifiedBits`: each
stratum a contiguous word-aligned range of every column, padding bits zero). Properties
`n_strata`, `sizes`, `n_counted`; `annotate(columns, exact=True)` returns the per-candidate
stratified statistics (M11 also `z_score`, `log10_p_score` (raw: no NaN rule), `mfc` and
`exact_method` (0 closed form, 1 convolution, 2 tilted, −1 not computed);
`hgsse.strata.sparse_strata_columns(sa, k)` turns them into the hit columns);
`describe()` the metadata. `permute_within(codes, rng)` is the
within-stratum permutation used by `null="block_permute"` with strata. The definitions are
in `hgsse.reference.g2_stratified` and docs/STATISTICS.md.

Low level (M11), on `(S, 2^k)` int64 tables (any S ≥ 1):

| function | returns |
|---|---|
| `_core.exact_log10_p_stratified(tables, min_stratum_size=20, method="auto", switch_pairs=_core.EXACT_TILTED_SWITCH_PAIRS)` | stratified exact log10 p; `method`: `"auto"` (tilted above `switch_pairs` = 10⁶ predicted pair terms, else the convolution), `"convolution"` (M6), `"tilted"` (falls back to the convolution if the error bound cannot be certified) |
| `_core.exact_stratified_detail(...)` (same arguments) | dict: `log10_p`, `method` (`"closed"` ≤ 1 informative stratum / `"convolution"` / `"tilted"`), `fallback`, `error_bound` (proven bound on \|Δ ln p\| of the tilted computation, ≤ `_core.EXACT_TILTED_MAX_LN_ERROR` = 2·10⁻⁹ (8.7·10⁻¹⁰ in log10); excludes the lgamma rounding shared with the convolution), `pair_terms`, `n_windows` |
| `_core.exact_stratified_counters()`, `_core.reset_exact_stratified_counters()` | process-wide counts by method (`closed`, `convolution`, `tilted`, `fallback`) |
| `_core.conditional_score_stratified(tables, min_stratum_size=20)` | dict: `z`, `log10_p`, `sum_mean`, `sum_var`, `n_informative` (no NaN rule) |
| `hgsse.reference.conditional_score_stratified(tables, min_stratum_size=20)`, `hgsse.reference.mean_min_fitted_cell(tables, min_stratum_size=20)` | executable definitions of the score (full support enumeration) and of `mfc` |

### Deriving strata

Helpers that turn labels, principal components or clade cuts into `strata=` labels and
decide what happens to cells below `min_size` (default 20, the engine's default
`min_stratum_size`, which skips smaller strata). They return a `LabelStrata` (`PCStrata`,
`CladeStrata`), which `scan(..., strata=obj)` and `twin_background(..., strata=obj)` accept
directly; plain labels stay accepted everywhere.

| function | returns |
|---|---|
| `strata_from_labels(labels, *, min_size=20, small="merge", sep="\|")` | `LabelStrata`. `labels`: one 1-D array, or several columns to cross (2-D `(M, m)` array, list of arrays, or dict `{"superpop": ..., "pop": ...}`, coarse to fine). `small="merge"`: a small cell falls back to its parent's remainder (`"EUR\|*"`), a small remainder one level further, finally to a global `"*"`; `"drop"`: label −1, `keep` False (scan `labels[keep]` on rows `keep`; passing such an object to `scan` raises); `"keep"`: left for the engine to skip (warned). **Recommended with many small groups: hierarchical labels** (`{"region": ..., "population": ...}`), so small groups pool within their region rather than into one global remainder. A `StrataWarning` is emitted when a merged remainder of several cells holds more than 10 % of the samples or is the largest stratum, and when single-column labels produce a global remainder of several cells; `report["remainders"]` lists them |
| `remainder_heterogeneity(strata, data, *, n_columns=2000, warn=True)` | dict: for each merged remainder the Fst-like 1-site frequency differentiation between its member cells (`fst`), against the differentiation between the counted strata (`fst_between`); `flag` and a `StrataWarning` when a remainder reaches half of `fst_between` (and Fst > 0.005): it is the most heterogeneous stratum. Run automatically by `scan(..., strata=LabelStrata)` and `structure_report` (`params["remainder_checks"]`, and a finding) |
| `principal_components(data, n_pcs=10, *, n_columns=3000, select="even", r2_max=0.2, ld_window=50, min_maf=0.01, standardize=True, n_iter=4, oversample=10, seed=0, columns=None)` | `PCA`: `scores` (M, n_pcs), `eigenvalues`, `variance_explained`, `columns`, `params`, `seconds`; randomised SVD of the centred, `sqrt(p(1−p))`-scaled matrix on a column subset (`"even"`: evenly spaced; `"random"`; `"ld"`: greedy LD pruning, r² < `r2_max` within the last `ld_window` kept). `data`: `Dataset` (only the chosen columns are unpacked), `_core.BitMatrix` or NumPy (M, L). Deterministic; M = 6,400 × 3,000 columns in about a second |
| `strata_from_pcs(data, n_pcs=2, method="bins", *, n_bins=2, n_clusters=None, min_size=20, small="merge", pca=None, seed=0, kmeans_n_init=4, **pca_kwargs)` | `PCStrata` (`.pca` holds the components). `"bins"`: quantile bins per PC (int or one per PC), crossed; `"kmeans"`: k-means++ on the first `n_pcs` scores. `report["pc_variance_captured"]`: share of each PC's variance between strata |
| `strata_from_clades(seq=None, threshold=None, *, n_clades=None, labels=None, min_size=20, small="merge", max_search=12, **cluster_kwargs)` | `CladeStrata` (`.clusters`: the `IdentityClusters`). Greedy identity clusters at `threshold`, or the threshold bisected for about `n_clades` clusters of ≥ `min_size`, or an external tree cut (`labels=`) |
| `unpack_columns(data, columns)` | (M, n) uint8 values of the given columns in the original sample order |

`LabelStrata` fields: `labels` (M,) int codes 0..S−1 (−1 dropped), `names` (S,), `keep`,
`sizes`, `min_size`, `small`, `report` (method, label columns, cell counts, `remainders`),
`warnings`, `cells` (M,) finest label cell of each sample;
`n_strata`, `n_counted`, `named_labels()`, `summary()` / `to_dict()`.

Cost and limits (docs/STATISTICS.md): finer strata split every table (power drops, worst at
k ≥ 4; the unidentifiable fraction rises) and slow the stratified scan roughly in
proportion to the number of counted strata; quantile bins of a continuous gradient keep
the within-bin part (`pc_variance_captured`: about 75 % of a uniform gradient's variance
with 2 bins, 89 % with 3); PCs of dense haplotype data need `select="ld"`, or they describe
haplotype blocks rather than ancestry.

---

## Group contrast (`hgsse.contrast`)

See also [Permutation threshold](#permutation-threshold-fwerpermutation) for a
Westfall–Young family-wise threshold of contrast scans (`fwer="permutation"`).

`scan(ds, topology, contrast=labels, strata=None, min_group_size=None, reference=None)`
tests whether the k-way term differs between groups of samples (definitions, exact test
and limits: docs/STATISTICS.md "Group contrast"; executable definitions:
`hgsse.reference.g2_contrast`, `exact_log10_p_contrast`, `exact_log10_p_contrast_cells`,
`brute_force_scan_contrast`).
The groups (× strata) are laid out as engine strata, so both CPU paths, complete-case
counting (CPU) and the CUDA strata kernel are reused; `ScanResult.extra["sample_strata"]`
is a `ContrastStrata`.

`build_contrast(labels, bits=None, *, M=None, strata=None, min_group_size=None,
min_stratum_size=None, reference=None, n_threads=None)` builds it directly (and
`scan_bits(..., sample_strata=cs, strata_score="contrast")` scans with it). Groups are
ordered reference first, then sorted. `ContrastStrata` adds to `SampleStrata`:
`group_names`, `reference`, `strata_names` (or None), `cell_group` (group of each
group × stratum cell, −1 for left-out strata), `group_sizes`, `min_group_size`,
`stratum_used`, `warnings`, `n_groups`, `stratified`, `exact_available` (True for every
design since M9c; before, two groups without strata only), `exact_kind` (which conditional
test applies, also `describe()["exact_p"]`), `annotate(columns, exact=True,
max_points=None, exact_method="auto", switch_work=None)` (`_core.annotate_contrast`;
`max_points` = the work cap of the exact p per candidate, default
`hgsse.contrast.EXACT_MAX_POINTS` = 2·10⁷, read at call time; `exact_method` / `switch_work`
choose the two-group computation (M15, below); the result's `exact_method` array (int8)
records it per candidate: −1 not computed, 0 trivial (fewer than two informative groups,
p = 1), 1 enumeration (M9c), 2 tilted (M15); `hgsse.contrast.EXACT_METHODS` names the codes)
and `describe()` (recorded as `Hits.meta["contrast"]` with `n_untestable` / `n_testable`;
`exact_max_points` records the cap, `exact_computation` which computations the design uses).
With `exact_p=True` `Hits.meta["contrast"]["exact_methods"]` counts the hits by computation
(`trivial`, `enumeration`, `tilted`, `capped`) (M15).

Low level (M9c, M15): `_core.exact_log10_p_contrast(tables, group, n_groups, min_size=20,
max_points=2e7, method="auto", switch_work=-1)` for (S, 2^k) cell tables with `group[h]` in
`[0, n_groups)` or −1 (left out) returns a dict: `log10_p`, `capped`, `work` (enumeration
work), `method` (`"trivial"` / `"enumeration"` / `"tilted"`), `fallback` (the tilted
computation was tried and its bound not certified, so the enumeration ran), `error_bound`
(tilted: proven bound on \|Δ ln p\|, ≤ `_core.EXACT_TILTED_MAX_LN_ERROR` = 2·10⁻⁹; excludes
the lgamma rounding shared with the enumeration), `predicted_work` (two groups: the
enumeration's work before its numerator walk, the switch measure; 0 for ≥ 3 groups) and
`n_windows`. `method`: `"auto"` — two informative groups (with or without strata) use the
tilted computation when `predicted_work` > `switch_work` (negative: `max_points`) or when
the enumeration is capped in its numerator walk, else the enumeration (bit-identical to
M9c); three or more groups always the enumeration (capped as before); `"enumeration"` — M9c
only; `"tilted"` — two groups: tilted, falling back to the enumeration if not certified.
`_core.exact_contrast_counters()` / `reset_exact_contrast_counters()`: process-wide counts
(`trivial`, `enumeration`, `tilted`, `fallback`, `capped`). `_core.g2_contrast(...)` takes the
same `max_points` (automatic method) and also returns `exact_capped` and `g2_het` (over all
cells), and its `log10_p_exact` is defined for every design.

Hits columns of a contrast scan (the generic `g2`, `z`, `unidentifiable`, `log10_p`,
`log10_p_exact` and the Bonferroni / BH columns refer to the contrast):

| column | shape | meaning |
|---|---|---|
| `g2_contrast` | (n,) | the LRT statistic (= `g2`) |
| `df` | (n,) | informative groups − 1 |
| `log10_p_contrast` | (n,) | χ²_df p (= `log10_p`) |
| `z_contrast`, `theta_diff` | (n,) | two groups: `sign(theta_diff)·√g2_contrast`, `θ̂_other − θ̂_reference` (±inf under separation, NaN if not informative); NaN for G > 2 |
| `log10_p_exact` | (n,) | exact conditional p (two groups without strata: Zelen-type; M9c: also two groups within strata and G > 2, on the group totals; STATISTICS.md); 0 when untestable, NaN when capped or with `exact_p=False` |
| `exact_capped` | (n,) bool | M9c: the exact p exceeded its work cap (`hgsse.contrast.EXACT_MAX_POINTS`); `log10_p_exact` is NaN, use `log10_p`. Since M15 only three or more groups (or a two-group table whose tilted bound is not certified) can be capped |
| `n_informative_groups`, `n_informative_cells` | (n,) | groups / cells that contributed; < 2 groups = untestable (`unidentifiable`) |
| `g2_sum`, `g2_common`, `theta_common` | (n,) | stratified statistics over all cells (null fit) |
| `theta_group`, `g2_group`, `log10_p_group`, `n_informative_cells_group` | (n, G) | within-group common fit, its 1-df test and χ²₁ p, informative cells per group |
| `theta_<g>`, `g2_<g>`, `log10_p_<g>` | (n,) | the same per named group, when every group name is a valid Python identifier and no name collides with another column |
| `group_table` | (n, G, 2^k) | per-group tables (summed over strata) |
| `cell_table` | (n, G·S, 2^k) | per-cell tables (`strata_tables=True`) |
| `g2_pooled`, `delta_pooled`, `z_pooled`, `log10_p_pooled` | (n,) | the ordinary pooled-table test |
| `carried_by` | (n,) str | direction (M9b): the name of the group with the larger within-group `g2_g`; `"reversed"` (two groups) when both within-group terms are nominally significant (\|z_g\| = √g2_g ≥ 2) with opposite signs; `"neither"` when no \|z_g\| ≥ 2. G > 2: the group with the largest `g2_g` (descriptive). A group named `"reversed"` / `"neither"` appears as `"group:<name>"` |

The contrast tests whether the term **differs**; it does not remove structure present in
the reference group. A reference term that the other group amplifies, weakens or reverses
is a legitimate hit (SELEX: of 1,317 pairwise hits of the background libraries, 13 % are
contrast hits carried by the background and 51 % carried by the selected library), so read
hits with their direction. `Hits.is_carried_by(group)` returns the boolean mask of the
hits carried by `group` (a label as passed to `contrast=`, compared as a string, or
`"reversed"` / `"neither"`; `ValueError` otherwise or for a non-contrast scan), e.g.
`h.loci[h.is_carried_by("selected")]` or `h.clump(5, mask=h.is_carried_by("selected"))`.
`Hits.meta["contrast"]` records `carried_by_rule` and `carried_by_counts`.

`log10_p_exact_testable_bonf` uses `n_testable` (candidates informative in at least two
groups). There is no `delta` column. With more than two groups `log10_q_bh` holds upper
bounds and `max_log10_p_bonf` converts with χ²₁ (conservative).

## Permutation threshold (`fwer="permutation"`)

`scan(ds, topology, contrast=labels, strata=None, fwer="permutation", n_perm=1000,
perm_seed=0, wy_depth=50)` (M19, `hgsse.permutation`) adds a Westfall–Young (single-step
min-P) family-wise threshold to a contrast scan: the scan is repeated `n_perm` times with
the group labels permuted (within strata with `strata=`), and each permutation's family
minimum p is recorded. What it tests, the exchangeability assumption and the depth caveat:
[STATISTICS.md, Permutation threshold](STATISTICS.md#permutation-threshold-fwerpermutation-contrast-only).

- **Statistic.** With `exact_p=True` (default) each candidate's exact contrast p
  (`log10_p_exact`; its asymptotic p where the exact p is capped, i.e. NaN), else the
  asymptotic p (`log10_p`). The family minimum is taken over the `wy_depth` best candidates
  by `g2_contrast` (the engine's top-K order), in the observed scan and in every permutation
  alike.
- **Column** `log10_p_wy` (n,): `log10((1 + #{b : m_b ≤ p}) / (n_perm + 1))`, never below
  `log10(1 / (n_perm + 1))`; NaN for hits ranked at or beyond `wy_depth`. Compare with
  `log10(alpha)`. Bonferroni, BH and every other column are unchanged.
- **`ScanResult.wy`** (`WYResult`): `n_perm`, `seed`, `depth`, `statistic`
  (`"exact_minP"` / `"asymptotic_minP"`), `within_strata`, `min_log10_p` (n_perm,) the
  permutation minima, `minimiser_rank` (n_perm,) the 0-based score rank of each minimiser,
  `exhausted` (n_perm,) the buffer held every candidate, `log10_p_stat` (n,) the observed
  statistic (NaN at rank ≥ depth), `log10_p_wy`, `n_tests_bonf` (`n_testable` for the
  exact p, `n_evaluated` for the asymptotic), `certified_depth` (two groups with the
  asymptotic p: the screen is exact at any depth), `boundary` (minimiser-depth diagnostic,
  below), `device` / `device_reason` of the permutation scans, `seconds`,
  `seconds_per_perm_median`, `est_seconds_upfront` (observed scan wall time × n_perm).
  Methods: `threshold(alpha)` (log10 t with `log10_p_stat ≤ t` ⇔ `log10_p_wy ≤ log10
  alpha`; `-inf` when `alpha · (n_perm + 1) < 1`), `threshold_ci(alpha, level=0.95)`
  (binomial order-statistic Monte Carlo interval), `adjust(log10_p)`,
  `fold_vs_bonferroni(alpha)` (`t / (alpha / n_tests_bonf)`), `describe(alpha)` (the dict
  stored as `Hits.meta["wy"]`, including the minima).
- **Depth diagnostic.** `boundary`: `zone_start` (the last 20 % of the buffer), `max_rank`,
  `n_near` (permutations whose minimiser sits in that zone, buffer not exhausted), `n_low` /
  `n_near_low` (the same among permutations whose minimum is at or below the 10 % quantile
  of the minima, i.e. those that set thresholds for alpha ≤ 0.1) and `flagged`. When flagged
  the scan emits one `hgsse.permutation.WYDepthWarning`: the threshold stays valid for the
  screened statistic, but a larger `wy_depth` may be more powerful.
- **Device and cost.** The permutation scans use `device=` as given; under `"auto"` the
  device is resolved once for them (no histogram), independently of the observed scan.
  Cost ≈ `n_perm` × (scan + `build_contrast` + the exact p of `wy_depth` hits). Progress and
  the up-front estimate are logged at INFO level on the `hgsse.permutation` logger.
- `hgsse.permutation.permutation_indices(M, n_perm, seed, strata_codes=None)` yields the
  permutations (index arrays) the scan uses.

## Sample hygiene (`hgsse.samples`)

Python helpers for the sample side, outside the engine; NumPy only, deterministic (seeded
where random). No sample weights: the engine counts samples. `seq` is any input
`Dataset.from_numpy` accepts (integer / character matrix, list of equal-length strings);
outputs that return rows return them in the same form. Missing symbols: negative integer
codes, NaN, or for characters `missing=` (default `"-."`; pass `"-.X"` for protein,
`"-.N"` for DNA).

| function | returns |
|---|---|
| `collapse_duplicates(seq)` | `Duplicates`: `unique` rows (first-occurrence order), `counts`, `index` (row → unique row), `first`; unpacks as `unique, counts, index`; `summary()` |
| `identity_clusters(seq, threshold, *, ignore_missing=True, missing=None, assign="best", block=1024)` | `IdentityClusters`: `labels` (M,), `representatives`, `sizes`, `identity` (to the representative), `n_clusters`, `keep_mask()`, `strata(min_size, small)`, `summary()` |
| `pairwise_identity(a, b=None, *, ignore_missing=True, missing=None)` | dense identity matrix (moderate sizes) |
| `relatedness(seq, *, low=0.30, high=0.70, ibs_markers=None, group=None, expected_freq=0.5, max_pairs=5e7, n_pairs=200000, seed=0)` | `Relatedness`: IBS mean / SD / quantiles, `n_pairs_low` / `n_pairs_high` (and the counts a normal fit to the bulk predicts), allele-frequency SD vs binomial, optional `groups`; `to_dict()` |
| `one_per_group(groups, *, seed=0, method="random")` | sorted indices, one sample per group |
| `strata_from_groups(groups, *, min_size=20, small="merge")` | `GroupStrata`: `labels` for `strata=`, `keep`, sizes, counts of small groups, `warnings`; `small` = `"merge"` (one remainder stratum, label −1), `"drop"` or `"keep"` |
| `compare_groups(inferred, truth)` | pair precision / recall, adjusted Rand, exact and pure group fractions |
| `clean_alignment(seq, *, max_col_gap=0.1, max_row_gap=0.1, min_cols=None, missing=None)` | `CleanAlignment`: kept `rows`, `cols`, the cleaned `matrix`, `col_gap_threshold`, `report` |

- **Identity** = identical observed symbols / positions observed in both (default), or /
  L with `ignore_missing=False` (missing never matches, not even missing). Clustering is
  greedy in input order: a sample joins the most identical (`assign="best"`, ties to the
  earliest) or the first (`"first"`) representative with identity ≥ `threshold`, else it
  becomes a representative. The representatives are exactly the classic greedy redundancy
  filter. Blocked one-hot matrix products: M = 19,917 × L = 337 protein takes 3–7 s.
- **Relatedness** IBS uses all pairs when M(M−1)/2 ≤ `max_pairs` (exact; required for
  `group`), else `n_pairs` random pairs. `group="low"|"high"|"both"` links pairs below
  `low` / above `high` and returns connected components. The frequency check compares the
  SD of allele frequencies across markers with `sqrt(p(1−p)/M)` at `expected_freq` (for
  crosses; pass None for natural populations).
- **clean_alignment** drops columns with gap fraction > `max_col_gap` (a float, or a ladder
  of increasing thresholds: the first that keeps ≥ `min_cols` columns, else the last), then
  rows with gap fraction > `max_row_gap` over the kept columns.

Which tool for which problem (docs/STATISTICS.md, "Related samples and phylogeny"):
duplicates → `collapse_duplicates`; relatedness (siblings, families) → `one_per_group`, not
strata; redundancy and clades in alignments → `identity_clusters` as a filter
(`representatives`) or as strata (`strata_from_groups(clusters.labels)`); gappy alignments
→ `clean_alignment`.

---

## Auto-tuner (`hgsse.tuner`)

```python
hgsse.auto_tune(ds, budget_minutes=15.0, device="auto", ks=(2, 3, 4, 5, 6), *, metric="g2",
                alpha=0.05, min_cell=5.0, families=("window", "split", "dilated"),
                max_lag=None, n_threads=None, benchmark=True, seed=0,
                gpu_budget_minutes=None, histogram=True, require_power=True,
                split_shapes=None, duplicates=True, count="testable", n_preflight=2000,
                testable_warn=0.10, strata=None, min_stratum_size=None) -> Portfolio
```

The tuner works in six steps:

1. **Summarise the dataset** (with the pre-flight alphabet report and, unless
   `duplicates=False`, the duplicate-row line `ds.duplicate_report()`; their warnings
   become notes).
2. **Measure LD decay** (`ld_decay`): mean r² by lag from sampled anchors, and the decay
   length, which is the first lag where the smoothed curve is within 2 standard errors of
   the 1/M background.
3. **Measure throughput per k** on `device` (`throughput`, cached per process).
   `benchmark=False` uses a nominal 2·10⁷·1024/M evaluations/s instead (10⁹·1024/M on the
   GPU). With `device="auto"` (default) each profile is calibrated on the device it will
   run on: the CPU rate is always measured, the GPU rate (CUDA usable, not complete-case)
   for orders whose largest configuration is within a factor 4 of the size rule; the
   profile takes the device with the smaller estimate (GPU: + 15 ms fixed cost; without a
   benchmark: the size rule), stores it in `Profile.device` / `device_reason`, and
   `est_seconds` is on that device. `hgsse.scan(ds, profile=p)` then runs on `p.device`.
   Complete-case data: CPU only.
4. **Enumerate a grid of configurations.** Windows use W from 2 to 2000. Splits use every
   block shape with total k, `inner_w` in {3, 5, 10, 15, 20, 30, 40}, `gap_min` = decay + 1
   and unbounded `gap_max`. Dilated topologies use `W_local` in {5, 10}, a few strides and
   `W_far` in {500, 1000, 2000}. Each configuration gets an exact candidate count,
   estimated seconds and a power summary (`power`).
5. **Select profiles.** Keep configurations within `budget_minutes` that pass the power
   check (expected smallest cell `M·MAF^k` at the median MAF ≥ `min_cell`;
   `require_power=False` keeps the others, flagged). For each family, k and block shape,
   keep the deepest.
6. **Pre-flight the testable fraction (M7.11)** of each of those deepest configurations
   (`testable_fraction` below, `n_preflight` candidates each, seeded by `seed`) and
   recompute `z_threshold` and `eps_detectable` over the Bonferroni count `count`:
   `"testable"` (default: the estimated `n_testable`, the count of the scan's
   `log10_p_exact_testable_bonf` and the allocator's default), `"evaluated"` (the estimated
   `n_evaluated`, the count of `log10_p_bonf` / `log10_p_exact_bonf`) or `"candidates"`
   (`Topology.count`, no pre-flight: the rule before M7.11; `n_preflight=0` does the same).
   Then return the Pareto front over (k ↑, span reach ↑, detectable ε ↓), computed within
   each family and block shape. Per order, the largest of these configurations is
   reported in `Portfolio.testable_by_order`; an order whose estimated testable fraction
   is below `testable_warn` gets a note and a `PowerWarning` ("most candidates at k = 5
   are not tests: ..."). `strata=` (as `scan(strata=...)`) changes only the pre-flight
   (a candidate with no informative stratum is not a test); complete-case datasets are
   pre-flighted with complete-case counting. The pre-flight costs about 0.05–0.5 s per
   configuration (`Portfolio.preflight_seconds`).

Since M8 the front is shape-aware: 2+2, 1+3 and 3+1 splits look for different
interactions, so they no longer eliminate one another (before, 1+3 and 3+1 always
dominated 2+2 of equal reach because they have fewer candidates). `split_shapes=[(2, 2)]`
still restricts the split family to the shapes you want. The portfolio only filters
profiles to the budget, each with its own threshold; to spend a budget on a *set* of
scans tested at one family-wise level, use the budget allocator below.

`throughput(k, *, M, metric="g2", device="cpu", n_threads=None, histogram=True,
min_seconds=0.05, target_seconds=0.5)` returns evaluations/s. On the GPU it warms the
device up once (about 1 s) and then times a scan of about `target_seconds` on a wide window
with random data. Its estimates were within 0.8–1.1× of the measured rate of 2–24 s scans
for k = 3, 4, 5 at M = 1024 and 2000. Narrow windows with few patterns per anchor run
slower than this estimate on the GPU.

**`Portfolio`** fields: `dataset_summary`, `ld` (decay curve dict), `profiles`,
`budget_seconds`, `device` (the requested one: `"auto"`, `"cpu"` or `"cuda"`), `metric`,
`throughput` (per k, on the requested device; the CPU under `"auto"`),
`throughput_by_device` (`{"cpu": {k: rate}, "cuda": {k: rate}}`, what was measured),
`n_considered`, `notes`, `tune_seconds`, `count` (the Bonferroni count of the power
figures), `preflight_seconds`, `testable_by_order` (`{k: dict}` with `config` (profile
name), `n_candidates`, `n_samples`, `exact`, `valid_fraction`, `fraction`, `fraction_lo`,
`fraction_hi`, `n_evaluated`, `n_testable`, `n_testable_lo`, `n_testable_hi`,
`min_cell_median`, `min_cell_p10`, `var_theta_median`, `var_theta_p90`, `confidence`,
`seconds`, `strata`, `complete_case`; the fields of `TestableEstimate`).

| method | effect |
|---|---|
| `names` | list of profile names |
| `portfolio[name]` | the named `Profile` |
| `len()`, iteration, `in` | as for a list of profiles |
| `summary()`, `print_summary()` | text summary |
| `to_dict()`, `to_json()`, `Portfolio.from_json(s)` | serialisation |

**`Profile`** fields:

| field | meaning |
|---|---|
| `name` | profile name, e.g. `"split_2plus2_w40_gap7"` |
| `family`, `k`, `params` | builder name, order and its keyword arguments |
| `metric`, `histogram`, `reduction` | scan settings |
| `candidates` | `Topology.count(L, c)` |
| `rank_space` | rank-space size, holes included |
| `span_reach` | longest span the topology can reach |
| `count`, `n_tests` | Bonferroni count rule (`"testable"`, `"evaluated"`, `"candidates"`) and the count used |
| `z_threshold` | two-sided Bonferroni z for `n_tests` tests |
| `eps_detectable` | `z_threshold / √M` |
| `n_testable`, `n_testable_lo`, `n_testable_hi` | pre-flight estimate of `scan().n_testable` and its 95 % interval |
| `testable_fraction`, `testable_fraction_lo`, `testable_fraction_hi` | estimate of `n_testable / n_evaluated` and its 95 % Wilson interval |
| `n_preflight` | candidates scored by the pre-flight (0: none) |
| `min_cell_sampled_median`, `min_cell_sampled_p10` | smallest cell of the sampled testable tables |
| `sparse_strata_fraction` | M11, scans with strata: pre-flight share of testable candidates with sparse strata (k ≥ 3, `mfc` < 3; their exact p, not the χ²₁ p, is the one to read); NaN otherwise |
| `maf_median`, `maf_p10` | MAF summaries of the valid columns |
| `min_cell_median`, `min_cell_p10` | expected smallest cell at those MAFs |
| `underpowered`, `underpowered_p10` | power-check flags |
| `est_seconds` | estimated scan time |
| `alpha`, `L`, `c`, `M` | settings and dataset size it was tuned for |
| `device`, `device_reason` | device the profile was calibrated for and why (None in older JSON: the auto rule applies) |

`topology()` builds the `Topology`. `to_dict()`, `Profile.from_dict(d)` and
`Profile.coerce(x)` convert to and from dicts and JSON.

**Other helpers:**

| function | returns |
|---|---|
| `power(M, maf_values, k, n_tests, *, alpha=0.05, min_cell=5.0)` | dict of power summaries |
| `z_threshold(n_tests, alpha=0.05)` | two-sided Bonferroni z |
| `expected_min_cell(M, maf, k)` | `M · maf^k` |
| `choose_reduction(...)` | the `"auto"` rule above |
| `ld_decay(ds, *, max_lag=None, n_anchors=400, seed=0)` | dict with `lags`, `r2`, `se`, `n_pairs`, `background`, `decay_length`, `reached` |
| `ld_decay_within_strata(ds, strata, *, min_stratum_size=None, max_lag=None, n_anchors=400, seed=0)` | M8b: the same curve within sample strata (labels or a `SampleStrata`), strata combined with weight M_s per informative pair: `lags`, `r2`, `se`, `background` (per lag), `n_pairs`, `decay_length`, `reached`, `per_stratum` (name, size, decay_length, reached), `max_stratum_decay`, `rule` |
| `testable_fraction(ds, topology, *, strata=None, min_stratum_size=None, n_samples=2000, seed=0, confidence=0.95, n_threads=4, tarone_alpha=0.05)` | `TestableEstimate` (below) |
| `wilson_interval(x, n, confidence=0.95)` | Wilson score interval of `x / n` |

**`testable_fraction`** (M7.11) is the pre-flight estimate of how many candidates of a
configuration are tests. It draws `n_samples` uniform random in-bounds candidates
(seeded: the same `seed` gives the same result; all candidates when there are at most
`n_samples`, then `exact=True`), drops those touching an invalid column, scores the rest
in the scan's mode (complete-case datasets: complete-case tables; `strata`: per-stratum
tables, unidentifiable = no informative stratum) and counts the unidentifiable ones by
the scan's rule. `TestableEstimate` fields: `k`, `topology`, `n_candidates`, `n_samples`
(valid candidates scored), `exact`, `valid_fraction`, `fraction` (estimate of
`n_testable / n_evaluated`) with `fraction_lo` / `fraction_hi` (Wilson), `n_evaluated`,
`n_testable` with `n_testable_lo` / `n_testable_hi`, `min_cell_median` / `min_cell_p10`
(smallest pooled cell of the testable tables), `var_theta_median` / `var_theta_p90`
(Woolf variance of the k-way log contrast), `confidence`, `seconds` (cost), `strata`,
`complete_case`, `sparse_strata_fraction` (M11: with `strata`, the share of the sampled
testable candidates that would carry `sparse_strata` — k ≥ 3 and `mfc` < 3 — i.e. whose
asymptotic p is not to be trusted; 0 at k = 2, NaN without strata), `prune_fraction` (M18:
share of the sampled valid candidates the CPU engine's pruning applies to — the margin of
the first k − 1 sites or, k ≥ 3, of a site pair of the pooled table has an empty cell; a
planning statistic, used by the allocator's CPU cost model); `to_dict()`. The
allocator's power sample (`n_power_samples`) is the same computation.

Since M12, with `tarone_alpha` (default 0.05; `None` skips it, and `auto_tune` / the
allocator do not request it) the estimate also carries a sampled **full-Tarone planning
estimate**: `tarone_alpha`, `n_testable_tarone` (the Tarone fixed point j solved on the
sample's p_min counts scaled to `n_evaluated`), `tarone_fraction` (share of the testable
candidates whose p_min can reach α/j) and `tarone_shift` (`log10(n_testable / j)`, how many
decades the exact-Bonferroni threshold would loosen with `scan(tarone="full")`). These are
**estimates for planning only** (no interval; a sample can undercount the candidates near
the threshold), never a Bonferroni denominator; the scan's count is exact or a proven
upper bound. Without `tarone_alpha` the fields are `None`.

---

## Budget allocator (`hgsse.allocator`, M8)

"Here's the compute I'm willing to pay to discover the next few things visible that we're
powered for." The allocator chooses a *set* of scans that together fit the budget, pushes
their reach up to it, and tests all of them at one family-wise level.

```python
plan = hgsse.allocate(ds, budget_minutes=15.0, *, orders=None, eps_cap=0.5,
                      objective="marginal", order_weights=None, alpha=0.05,
                      alpha_split="union", count="testable", powered_at="median",
                      min_cell=5.0, families=("window", "split", "dilated"),
                      split_shapes=None, device="auto", strata=None,
                      min_stratum_size=None, strata_score="common", structure=None,
                      local_null=None, calibration="sample", n_calibration=20000,
                      n_power_samples=1000, benchmark=True,
                      bench_seconds=0.1,  # or "auto" (M8c)
                      retain_factor=100.0, n_threads=None, seed=0,
                      split_gap="auto", cost_model=None) -> Plan
plan.print_summary()
res = plan.run(ds)                  # -> PlanResult
res.significant()                   # rows with plan-level adjusted p <= alpha
curve = hgsse.allocator.marginal_return(ds, 15.0)   # what each doubling buys
plan2 = hgsse.allocate(ds, 2.0, cost_model=plan)    # M8d: re-plan, no benchmark
```

**Keys and ladders.** Every (order k, family, block shape) is a *key* (`window`,
`split 1+3`, `split 2+2`, ..., `dilated`), with a ladder of configurations from the
tuner's grid (window W; split `inner_w` with `gap_min` beyond the LD decay; dilated).
At most one scan per key enters the plan.

**Split gap under strata** (M8b). Without strata `gap_min` = pooled LD decay + 1
(`hgsse.tuner.ld_decay`). With `strata=` (`split_gap="auto"`, default) it is one past the
LD decay measured *within* the strata, `hgsse.tuner.ld_decay_within_strata(ds, strata)`:
the same anchors, lags and detection rule, r² computed per counted stratum from that
stratum's own frequencies over pairs polymorphic in it (background 1/M_s), and the strata
combined with weight M_s per informative pair (size-weighted; see STATISTICS.md, "LD decay
within strata"). Pooled LD includes the between-stratum frequency differences that the
stratified statistic removes, so on pooled ancestries the pooled decay sits at the cap
(2,000 loci) and the far splits lose most of their reach. `split_gap="pooled"` keeps the
pooled decay (the M8 behaviour). `plan.dataset_summary` has `linkage_decay_length` (the
one used), `linkage_decay_length_pooled`, and with strata
`linkage_decay_length_within_strata` and `linkage_decay_within_strata` (per-stratum decay
lengths, `max_stratum_decay`, the rule); a note states both values. The dilated stride
option `decay + 1` keeps the pooled decay.

**Objective** (owner decision). `orders` are the orders that matter (default: every order
2..6 that is powered); `eps_cap` caps the detectable ε. The allocator first *secures*, in
order of cost, the cheapest powered configuration of every key that fits, then *spends*
the rest greedily by the largest marginal gain `w_k · Δ ln(testable candidates) / Δ
seconds` (`order_weights` `w_k`, default 1), moving one key up its ladder per step. No
step is taken that would leave any chosen scan unpowered at the plan's joint threshold.
When a key's cheapest powered configuration would leave a chosen scan unpowered, the next
affordable configurations of its ladder are tried (detectable ε is not monotone in reach:
short windows hold the most skewed LD tables), and keys rejected this way are retried after
each extension round, until nothing changes.
`objective="equal_time"` gives every covered order the same share of the budget; a dict
`{k: fraction}` fixes the split.

**Joint multiple testing.** Weighted Bonferroni over the whole plan: scan s gets weight
`w_s` (Σ w_s = 1) and its tests the per-test level `alpha · w_s / N_s`, with `N_s` its
testable count (`count="testable"`, the scan's `n_testable`; `"evaluated"`:
`n_evaluated`). `alpha_split="union"` (default) sets `w_s ∝ N_s`, a single threshold
`alpha / Σ N` over the summed counts; `"equal"` gives every scan `1/S`; `"weights"`
splits by `order_weights`. Each hit gets `log10_p_plan = min(0, log10_p_exact + log10(N_s
/ w_s))` (exact conditional p; `log10_p_plan_asym` from χ²₁) and `significant`.
Candidates reachable by two scans (a window and a dilated scan, a window and a split with
a long window) are counted in both (conservative); the combined table keeps one row per
column tuple.

**Power over testable candidates.** `n_power_samples` random candidates per configuration
are scored in the plan's mode (strata, complete-case; the same computation as
`hgsse.tuner.testable_fraction`, M7.11): the valid and unidentifiable
fractions give the testable count `N ≈ C · f_valid · (1 − f_unid)`; the testable tables
give the smallest cell and the variance of the k-way log contrast θ̂, `V = Σ_c 1/(n_c +
½)` (with strata `1 / Σ_s 1/V_s`). The detectable θ at the joint threshold (50 % power)
is `z_s · √V`, reported as `ε = tanh(θ / 2^k)` (equal to the tuner's `z/√M` for balanced
tables) at the median and the 10th-percentile testable profile (90th percentile of V). A
configuration is powered when ε at `powered_at` ("median" or "p10") is at most `eps_cap`
and the median smallest cell of the testable sample is at least `min_cell`.
Identifiability depends only on the (k − 1)-way margins, so the testable count is
selection-safe for the exact conditional p-value. The plan itself depends on the data only
through these summaries of random candidates.

**Cost model** (mode-aware; long CPU windows since M8b). Seconds = fixed cost +
candidates / rate per (device, key), in
the plan's mode (top-K at the plan's retention threshold, histogram, sample strata,
complete-case, local null). Per (device, k) window scans of growing size on the dataset
itself give the fixed cost and rate (affine fit of the two largest; per point the engine
best of two runs plus the hit annotation timed once, on the second run's hits, since M8c;
the ladder grows until a scan takes the target time and at least twice the smallest
benchmark scan, so that the slope does not come from the fixed-cost range); every other family / shape gets its own rate from one scan of its own kind sized
to about the target time (`bench_seconds`, GPU 3×). `device="auto"` runs each scan on the
device with the smaller estimate, within the capability table (complete-case: CPU); the
GPU is only benchmarked for orders whose largest configuration is near the GPU size rule
and would take ≥ 50 ms on the CPU. GPU plans include one warm-up
(`gpu_warmup_seconds`, 0.3 s), and run their GPU scans first. `benchmark=False` uses the
`bench/RESULTS.md` rates (`SEED_RATES`; rough). Calibration is priced too:
`calibration="sample"` (default) scores `n_calibration` random candidates per scan for
`lambda_gc` / `lambda_q95` (a subsampled pass); `"histogram"` runs every scan in
histogram mode; None skips it. Planning costs roughly `2 × bench_seconds` per key and
device (about 15 s for 11 keys on two devices at the default) plus the power samples,
plus on the CPU the M8b long-window and large-scan runs below.

*Long CPU windows (M8b).* On the CPU the time per candidate keeps falling with the window
length (on the 1000 Genomes founders with super-population strata, k = 3: 92 ns at W = 25,
54 ns at W = 100, 32 ns at W = 300, 27 ns at W = 750), so the affine fit on short windows
overestimated long windows 2.5–4×. The cause is mostly the top-K pruning, not the reuse of
(k − 1)-prefix work: a far-apart candidate's g2 bound falls below the retention score and
below the running top-K cut and it is skipped after the bound, and in a long window most
candidates are far apart (the share of near candidates falls like the prefixes per candidate
x = P / C ≈ (k − 1) / W); the per-prefix cost is small (about 14 ns per prefix with five
strata against 27 ns per candidate). For every order the CPU window benchmark therefore adds
a *long-window curve*: at up to three window lengths between the ladder's last window and
the longest window of the order's grid (ratio ≤ 4 between neighbours), the window is
*thinned* (whole prefix groups, the middle one of each of at least 8 equal runs; beyond
that every s-th completion, at least 8 per group) to about the benchmark target time and run
with `top_k` scaled by the thinned fraction, which keeps the top-K cut at the same quantile of
the scores as in the full scan. With the hit annotation off, the difference between that scan
and one a third of its size gives the engine seconds per candidate m(x) (fixed cost removed);
one annotated run keeping at least 300 hits, timed in parts (engine, annotation), gives the
annotation seconds per retained hit h (exact p; 0.4–0.7 ms per hit at k = 2 with five
strata) and the retained hits H of the full window (at most `top_k`); when the thinned scan
keeps fewer hits than its `top_k` (the cut does not bind) its second engine run is that
annotated run (M8c). h is measured per window length: it is not constant within an order
(k = 2 with five strata: 0.38 ms per hit in the ladder's W = 2 window, 0.73 ms in the long
windows), so one annotation run per order would misprice long k = 2 windows. A window longer than the ladder's last one is priced
`h · H + C · m(x)`, with m interpolated in log x – log m and h, H in log x (flat beyond the
measured range); `prefix_count(topo, L, c)` (in `hgsse.allocator`) is the exact number of
prefix groups P the engine forms. The curve is reported under
`cost_model["cpu"]["k=… window"]["long_windows"]`.

The same top-K effect makes a large split or dilated configuration cheaper per candidate
than its benchmark scan (a split key was overestimated about 2× on the coalescent design of
`validation/allocator_cost.py`). On the CPU each non-window key takes the engine seconds of
its benchmark scan at the plan's `top_k` (from the timed parts) and re-runs that scan
without the annotation with `top_k` scaled by C_bench / C_target for the key's largest
configuration (and for the geometric midpoint when the two are more than 100× apart); the
re-run is skipped when the benchmark scan kept no more hits than the scaled `top_k` (the
cut never binds, so it would do the same work; M8c); m(C) is interpolated in log C and a configuration above
the benchmark is priced `h · H + C · m(C)` (`cost_model[...]["large_scans"]`).

Extra benchmark cost on the CPU, per order: the long-window curve (per long length, at most
three: two engine runs of the thinned window, two of one a third of its size, and one
annotated run unless the second engine run already is it); per non-window key: one
engine-only re-run of its benchmark scan per target size whose scaled `top_k` the scan's
hits exceed (`bench_seconds` in `long_windows` / `large_scans`). Planning the whole budget
ladder of `validation/allocator.py` (orders 2–6, three families, default `bench_seconds`,
12 threads, cold; medians of three on a machine shared with another job) M8 → M8b → M8c
(`validation/allocator_plan_time.py`): CPU 3.5 → 7.3 → 4.6 s (EUR founders), 3.6 → 8.9 → 4.4 s
(AFR founders), 14.5 → 46.5 → 14.4 s (all founders, five strata), 72 → 190 → 87 s (the same
with `bench_seconds=1.0`); GPU 4.1 → 4.4 → 3.8 s, 5.1 → 6.8 → 4.8 s, 42.5 → 47.5 → 29.2 s.
M8c removed benchmark work, not cost-model terms: the prefix groups of a pattern table are
found as runs of its sorted rows (`np.unique` on rows took 15–17 s of the founders' M8b
planning), a benchmark point annotates its hits once (M8b: twice), the engine / annotation
split of the ladder's last window and of each shape's benchmark scan is reused instead of
re-run, a scaled-`top_k` re-run is skipped when the cut cannot bind, and the annotation of
more than 2,000 hits is projected from 1,000 evenly spaced ones when that projects to at
least 0.5 s (exact p with sample strata; within 0–3 % of the full annotation on the
founders, 3.9–7.6 s for 10,000 hits). The GPU keeps the affine fit: its seconds
per candidate are constant beyond the fixed-cost range (founders, k = 3, W = 300 → 750 →
2,000: 0.136 / 0.14 ns per candidate single ancestry, 0.60 / 0.62 ns with strata). Since M8b
the GPU window ladder never stops at a single point: with sample strata the annotation of
the retained hits can reach the target time alone, and the fit then fell back to the seed
rate (2× over for long k = 3 windows on the quick founders slice).

*Planning time and the budget (M8c).* The benchmark is a fixed cost of planning: every
order and shape that is powered is benchmarked once per planner, whatever the budget (one
`allocate` at 30 s, 2 min or 10 min costs about what the whole `marginal_return` ladder
does). A plan whose `plan_seconds` exceed `PLAN_TIME_WARN_FRACTION` (0.25) of its budget
carries the note "planning took … s, … % of the …-s budget …" and a `PlanWarning`.
`bench_seconds="auto"` (opt-in; the default stays 0.1) scales the CPU benchmark target with
the budget, budget / 1200 within [0.025, 0.1] s, and keeps the GPU target at 0.3 s (a GPU
target inside the GPU's fixed-cost range is not representative: M8b,
`validation/results/allocator_cost.md`); `marginal_return` sizes it for the largest budget
of its ladder. Its effect on planning time and accuracy is in the M8c progress log.

*Planning cost and the budget (M8d).* What the benchmark measures is unchanged (the same
terms and formulas); M8d removes work that cannot change a plan for the budget at hand and
repeats that bought nothing:
- the long-window curve of an order is measured in ascending window length and stops at the
  first measured length priced above the largest budget the planner plans for
  (`allocate`'s budget; `marginal_return`'s largest). A scan's time does not fall when its
  window grows (a longer window does all of a shorter one's work), so every longer window
  is unaffordable too; it is priced at the last measured cost per candidate (flat, above
  the budget). The entry records `truncated` (`budget_seconds`, `W_measured`,
  `W_skipped`); a later, larger budget on the same planner or cost model measures it
  again, further;
- a benchmark scan whose engine-only run takes at least max(0.25 s, 2 × `bench_seconds`) is
  timed once (no best-of-two repeat) and its own hits are annotated;
- an annotation projected to at least 2 s from 300 evenly spaced hits is priced by that
  projection (founders, five strata, k = 2: 1.01–1.12 of the full annotation; the M8c
  1,000-hit rule applies below 2 s);
- on the GPU the window ladder annotates the hits of its first point and of the two points
  the fit uses (the others are priced at the last measured seconds per hit for the stop
  rule only), takes no point predicted above 10× its target (was 20×: with strata the k = 3
  ladder of the founders took a 3.2–3.4-s point in some runs; the slope matched the
  shorter ladder's within 4 %), and its target is 3 × max(`bench_seconds`, 0.1) (a smaller
  explicit `bench_seconds` no longer shortens the GPU benchmark into its fixed-cost range;
  the default is unchanged);
- window and dilated configurations of the grid are counted in closed form and their
  topologies built on first use; the benchmark reuses the ladder's own topologies.

*Pruning in the CPU cost (M18).* The CPU engine prunes untestable candidates
(`scan(prune=True)`), so its cost per candidate depends on the data. The allocator's CPU
cost model is benchmarked on the dataset itself with the pruning engine, so the pruned share
is already part of the measured cost. Every CPU cost entry records `prune_share` (the
pruned share of its largest benchmark scan), and the planner can rescale a configuration's
per-candidate cost by `(1 − f_cfg) / (1 − prune_share)` (`f_cfg` = the `prune_fraction` of its
power sample), but this is **off** (`_Planner.prune_costs = False`): on 1000 Genomes rare
variants at k = 3 it moved actual / estimate from 1.03–1.11 to 0.63–0.79, and elsewhere it
was ≈ 1 (validation/investigations/distinct_and_pruning/results/allocator_prune.md).
`scan(device="auto")` uses the sampled pruned share for its CPU-versus-GPU rule (its CPU
throughput is a fixed model, not a benchmark on the data).

*Reusing the cost model (M8d).* `plan.costs` (and `marginal_return(...).costs`) is a
`hgsse.allocator.CostModel`: the measured entry per (device, k, family, shape), the
calibration-scoring rate and the per-configuration draw rate, with a `fingerprint` of what
they depend on — the dataset (M, L, c and a digest of its bits; complete-case), the sample
strata (digest), histogram / local-null mode, `n_threads`, the split decay length,
`bench_seconds` and its GPU floor, the long-window model. `allocate(ds, ...,
cost_model=plan)` (a `Plan`, a `MarginalReturn`, a `CostModel` or its `to_dict()`) uses the
entries when the fingerprint matches — no benchmark scan for them, the same estimates, so
the same plan for the same budget — and otherwise ignores the model with a note and a
`PlanWarning` naming the field that differs. Devices, orders or shapes the model lacks are
measured; a long-window entry measured for a smaller budget is measured again. The
seed-dependent power samples are not part of it (a re-plan draws them again).
`CostModel.summary()`, `to_dict()` / `from_dict()`, `to_json()` / `from_json()` keep and
inspect it (format `hgsse.cost_model/1`). The module-level benchmark cache of a session
(M8) still applies when no model is passed.

*Planning-time guard (M8c, M8d).* A plan whose `plan_seconds` exceed
`PLAN_TIME_WARN_FRACTION` (0.25) of its budget carries the note and `PlanWarning`
"planning took X s, Y % of the B-s budget …", which since M8d states the benchmark's part,
the budget from which planning is within 25 % (about 4 × X), and what to do: re-plan with
`cost_model=plan` (the planning time without the benchmark is given), plan several budgets
with `marginal_return` (one benchmark), or trade accuracy for time with a lower
`bench_seconds` / `benchmark=False`. Measured planning shares per arm, device and budget
are in the M8d progress log (`validation/allocator_plan_time.py --single`).

**Structure input.** `structure=` a `StructureReport`: with `treatments` "strata" the plan
takes the labeling it recommends from a dict `strata={name: labels}` (fewest counted
strata among those with λ_q95 ≤ tol); "dedup" and "twins" become notes and a
`PlanWarning` (the plan cannot de-duplicate). `strata_score` must be "common" (the
joint test uses the common-effect exact p-value).

**`Plan`**: `scans` (`PlanScan`, in run order), `budget_seconds`, `est_seconds`,
`budget_left`, `gpu_warmup_seconds`, `alpha`, `alpha_split`, `count`, `n_tests_est`,
`objective`, `orders`, `eps_cap`, `powered_at`, `order_weights`, `not_covered`, `mode`,
`cost_model`, `notes`, `plan_seconds`, `dataset_summary`; `names`, `covered`,
`plan[name]`, `summary()` / `print_summary()`, `to_dict()` / `to_json()` /
`Plan.from_json(s)`. **`not_covered`** lists every (order, family, shape) left out with
`reason` — "not affordable" (with `budget_needed_seconds`), "not powered" (testable
fraction, median smallest cell, ε at the joint threshold vs the cap), "not powered at the
joint threshold" (powered alone, but adding it would leave another scan above the cap)
or "not supported" (e.g. dilated at k = 2, no configuration fits L) — and `detail`.

**`PlanScan`**: `profile` (a tuner `Profile`; `hgsse.scan(ds, profile=s.profile)` runs
it), `key`, `shape`, `candidates`, `testable_est`, `tests_est` (the Bonferroni count
used), `valid_fraction`, `testable_fraction`, `est_seconds` (`est_scan_seconds` +
`est_calibration_seconds`), `device`, `device_reason`, `alpha_weight`, `log10_level`,
`z_joint`, `theta_detectable_median` / `_p10`, `eps_detectable_median` / `_p10`,
`min_cell_median` / `_p10` (sampled testable tables), `lambda_q95_sample`, `stage`
("secured" or "extended"), `cumulative_seconds`.

**`plan.run(ds, *, strata=None, stop_at_budget=True, budget_slack=1.0, top_k=10000,
retain_factor=100.0, n_threads=None, seed=0)`** runs the scans in order. Each scan keeps
the candidates whose asymptotic p is within `retain_factor` (× 4 for count uncertainty)
of its planned per-test level, at most `top_k`, and annotates them with the exact
p-value. Afterwards the levels are recomputed from the realised counts (planned estimates
for scans not run, which keep their share of alpha), and every hit gets `log10_p_plan`,
`log10_p_plan_asym`, `significant` and `Hits.meta["plan"]`. A scan whose realised level
is looser than its retention level is flagged (`retention_ok=False`, `PlanWarning`).
`stop_at_budget`: a scan is not started when elapsed time plus its estimate exceeds
`budget_slack × budget_seconds` (reported in `not_reached`).

**`PlanResult`**: `scans` (per scan: `ran`, `device`, `est_seconds`, `actual_seconds`,
`ratio`, the scan / calibration split of both, `n_evaluated`, `n_testable`,
`testable_est`, `n_retained`, `truncated`, `n_significant`, `lambda_gc`, `lambda_q95`,
`alpha_weight`, `n_tests`, `log10_level`, `retention_ok`), `results` (the
`ScanResult` per scan), `not_reached`, `seconds`, `gpu_warmup_seconds`, `hits` (combined
table: `scan`, `k`, `family`, `shape`, `loci`, `columns`, `orig_pos`, `label`, `score`,
`g2`, `z`, `log10_p`, `log10_p_exact`, `log10_p_plan`, `log10_p_plan_asym`,
`significant`, `unidentifiable`, `also_in`; sorted by `log10_p_plan`),
`significant()`, `n_significant`, `to_pandas()`, `to_arrow()`, `to_parquet(path)`
(metadata key `hgsse`, format `hgsse.plan_hits/1`), `summary()`.

**`marginal_return(ds, budget_minutes=15.0, *, factors=(0.25, 0.5, 1, 2, 4, 8, 16),
min_gain=0.05, **allocate_kwargs) -> MarginalReturn`** re-runs the allocator on a ladder
of budgets with one cost model and power sample. `rows` (per budget: scans, orders, keys
with reach / candidates / testable / ε, best ε per order, log10 Σ N), `steps` (what each
step buys: a new order, a new shape, a longer reach or more candidates for a key, a lower
detectable ε at an order) and `stops_paying_at` (first budget whose step buys no new
order or shape and adds less than `min_gain` to log10 Σ N). More tests raise the joint
threshold, so ε at an order usually *rises* with the budget; the curve shows that
trade-off.

---

## Calibration (`hgsse.calibrate`)

**p-values and multiple testing.** All work on `log10 p`.

| function | returns |
|---|---|
| `log10_p_chi2_1(g2)` | vectorised χ²₁ survival |
| `bonferroni_log10(log10_p, n_tests)` | Bonferroni-adjusted values |
| `bh_log10_tail(log10_p, n_total, *, is_prefix=True)` | `(log10_q, exact)` for a retained tail of `n_total` tests (see STATISTICS.md) |
| `bh_adjust(p)` | plain BH on a complete array of p (not log10) |

**Histogram nulls.**

| function or constant | meaning |
|---|---|
| `lambda_from_histogram(hist, quantile=0.5, *, return_censored=False)` | `Q_q(g2)/Q_q(χ²₁)` from a signed-z histogram; with `return_censored`, `(lambda, censored)` (censored: the quantile is in the overflow bin, lambda is a lower bound) |
| `gc_adjust_log10_p(g2, lam, *, clamp=True)` | χ²₁ tail at `g2/lam`; lam < 1 treated as 1 when `clamp` |
| `hist_abs_z_quantile(hist, q, *, return_censored=False)` | \|z\| quantile from a signed-z histogram (65536 and censored in the overflow bin) |
| `abs_z_counts(hist)` | fold a signed-z histogram into 291 \|z\| counts (bins `[ABS_Z_LO[j], ABS_Z_HI[j])`) |
| `remove_unidentifiable(hist, n)` | subtract unidentifiable counts from the z = 0 bin |
| `CHI2_1_MEDIAN`, `ZERO_BIN` | constants: median of χ²₁, bin index of z = 0 |

**`StrataSpec`** configures the local null, which can also be passed to `scan(local_null=...)`
as a dict:

```python
StrataSpec(region_size=None, max_regions=200, maf_edges=(0.1, 0.2, 0.3, 0.4),
           span_edges=(), min_count=1000, quantile=0.95, allow_deflation=False)
```

| field | meaning |
|---|---|
| `region_size` | loci per region; `None` means `ceil(L / max_regions)` |
| `maf_edges` | edges of the MAF bins of a candidate's lowest-MAF column |
| `span_edges` | optional bins of `last − first` locus |
| `min_count` | strata with fewer candidates are widened |
| `quantile` | quantile q of the stratum lambda |
| `allow_deflation` | `False` clamps lambdas below 1 to 1 |

`resolve(ds)` returns the engine arguments, and `to_dict()` / `coerce(x)` convert.

**`LocalNull`** is built by `scan` and holds:

- `hist` (regions, MAF bins, span bins, 582) and `unidentifiable`;
- `region_size`, `maf_edges`, `span_edges`, `spec`;
- `n_regions`, `n_maf_bins`, `n_span_bins`, `lambda_global`, `lambda_global_censored`.

| method | returns |
|---|---|
| `strata_of(loci, columns)` | stratum indices |
| `assign(loci, columns)` | per candidate: region, maf_bin, span_bin, level, n, lam (unclamped), censored |
| `stratum_table()` | per stratum: region, maf_bin, span_bin, n, `lambda` (unclamped), `lambda_censored`, `lambda_used` (clamped as for p-values), `lambda_q95`, `lambda_q95_censored` |
| `stratum_lambdas(quantile=None)` | `(lambda, censored)` arrays per stratum at any quantile |
| `clamp_lambda(lam)` | lambda as applied to p-values |
| `adjust_log10_p(g2, lam)` | local-null p-values |
| `lambda_by_maf()`, `count_by_maf()` | summaries by MAF bin |
| `describe()` | JSON summary |

**Permutation null.**
`block_permute_null(ds, topology, *, metric="g2", n_permutations=5, segment_length=None,
top_k=1000, min_score=None, histogram=False, seed=0, n_threads=None, path="fast",
sample_strata=None, strata_score="common")` runs the segment-permutation null for split
topologies and returns a `PermutationNull` (with `sample_strata`, samples are permuted only
within strata and every replicate is a stratified scan):

- `tails`, `complete`, `n_evaluated`, `histograms`;
- `segment_length`, `n_permutations`, `seed`, `frac_decoupled`, `metric`;
- `null_counts(scores)`, `efdr(scores)` → `(efdr, censored)`, and `describe()`.

`default_segment_length(topology)` returns the default `segment_length`. The scan
currently runs the permutation replicates on the CPU, even with `device="cuda"`.

### Matched local background (`twin_background`)

```python
twin_background(ds, targets, n_twins=8, *, metric="g2", blocks=None, block_shift="joint",
                min_shift=None, max_shift=None, exclusion=1, maf_match="abs", maf_tol=0.1,
                maf_edges=(0.1, 0.2, 0.3, 0.4), exclude_targets="auto",
                exclude_unidentifiable=True, prefer=None, widen="auto", shortfall="keep",
                alternative="greater", n_permutations=999, seed=0, selected=None,
                units="columns", channels=None, n_threads=None, stacklevel=2, strata=None,
                min_stratum_size=None, strata_score="common", min_complete=None,
                ld_match=None, ld_tol=None, search="staged") -> TwinResult
```

This function draws `n_twins` matched control tuples ("twins") per target, scores them with
the same statistic, and reports per-target and aggregate contrasts. Read
[STATISTICS.md](STATISTICS.md#matched-local-background-twin_background-k-twins-target-side)
before using it, in particular the difference between its two uses and the selection-bias
caveat. Twins calibrate regional site effects for **pre-specified** targets; they are not
a null for hits found inside LD and do not fix pooled ancestry (sample strata do). Python
only, on top of `annotate_columns`. It handles 50 000 targets × 8 twins at k = 4 in about
1 s on 24 threads.

| argument | meaning |
|---|---|
| `targets` | `(n, k)` int array of columns (`units="columns"`) or loci (`units="loci"`, with `channels` if `c > 1`), or `Hits` / `HitArrays` / `ScanResult` |
| `metric` | `"g2"`, `"z"` (signed), `"abs_z"`, `"coinfo"`, `"parity"` (absolute values). The twins' g2 and z are always kept |
| `blocks`, `block_shift` | block sizes (default one block); `"joint"` shifts all blocks together, `"independent"` gives each block its own shift |
| `min_shift`, `max_shift` | `min_shift` ≤ \|shift\| ≤ `max_shift` loci. `min_shift=None`: block span + 1, falling back per target on short sequences to `min(span + 1, max(1, (L − extent) // 4))` and then 1 (`min_shift_level` 0 / 1 / 2) when fewer than `2 * n_twins` such shifts fit (geometry) or, on a short sequence (both ends within 4 × the unwidened `max_shift`) whose shift range reaches both ends, when fewer than `2 * n_twins` shifts are **eligible** (valid, MAF-matched, outside the exclusion zone; M7.6c). Targets with enough eligible shifts and long sequences are unchanged. `max_shift=None`: `max(200, 2 * span)` per target. Both capped at `L − 1`. `n_eligible` holds the eligible shifts per target; `params["eligible_shifts"]` summarises them (quantiles, `threshold` = `2 * n_twins`, `n_below_threshold`, `min_shift_level_counts`) |
| `exclusion` | twin loci are at least this far from every locus of their own target |
| `maf_match`, `maf_tol`, `maf_edges` | per-column MAF matching: `"abs"` (\|Δ\| ≤ tol), `"rel"` (\|Δ\| ≤ tol·MAF), `"bin"` (same bin) |
| `exclude_targets` | `"auto"` (default): twin loci avoid every target's loci when the targets cover under 10 % of the valid loci (`params["target_locus_cover"]`), otherwise not; `True` / `False` force it. Resolved value in `params["exclude_targets"]` |
| `exclude_unidentifiable` | replace unidentifiable twins with the next eligible shift (in rounds: the candidate pool doubles until `n_twins` identifiable twins are found or the eligible shifts run out); leave unidentifiable targets out of the aggregate |
| `prefer` | `None` (default): `"random"` with `search="staged"`, `"nearest"` with `search="nearest"`. `"random"` (hashed order; deterministic and nested in `n_twins` at the same widening level) or `"nearest"` (by distance, hashed ties); `"random"` with `search="nearest"` raises |
| `search` | `"staged"` (default; the per-k rules of `max_shift`, `widen` and `min_shift` in this table) or `"nearest"` (M10, plan §21; opt-in until the switch of the default is decided): one rule for every k and sequence length. The match (`maf_tol`, validity, exclusion, identifiability, `ld_match`) is never relaxed automatically; eligible shifts are taken in order of distance from `min_shift` outward to the sequence ends until `n_twins` are found (seeded left / right tie-break); no default `max_shift`, no automatic widening, no short-sequence test. Default `min_shift`: span + 1, and a target with fewer than `n_twins` twins there is searched again from 1 (overlapping shifts), keeping the search with more twins (`min_shift_level` 0 / 2). Fewer than `n_twins` is normal: one `TwinShortfallWarning` per call summarises it (when at least 10 % of the targets are short or one has none), targets with none are left out of the aggregate, and `params["twins_per_target"]` / `params["twin_distance"]` give the distributions (mean, min, 10/25/50/75/90 % quantiles, max; distance = `\|shift\|`, largest over blocks). An explicit `min_shift` is the start distance (no fallback), an explicit `max_shift` caps the distance, explicit `widen` levels apply as written (shift factors multiply an explicit `max_shift`; tolerance levels are marked in `params["n_widen_tol"]`). `max_shift_used` is the radius searched, `n_eligible` the eligible shifts within it. Passed through `Hits.twins`, `ScanResult.twins` and `structure_report(twin_kwargs=)` |
| `widen` | levels `(shift_factor, tol_factor)` for targets that are short of twins. `"auto"` (default): at k ≥ 4 the shift-only levels `((2, 1), (4, 1), (8, 1), (16, 1))`; at k = 3 the same followed by `(16, 2), (16, 4)` (a last resort for targets still short of twins, in practice on short sequences where shifts are capped at `L − 1`; this k = 3 exception is empirical, not derived: the same loosening was anti-conservative at k = 2 (HIVdb, Neisseria MLST, mitochondrial genomes) and at k = 4 (1000 Genomes EUR); at k = 3 no gated null has failed anti-conservatively, but the levels have moved z_rank both down and, inside the gate, up; it stays on the evidence table in STATISTICS.md, "The k = 3 tolerance exception is empirical", plan §21.6 and §21.8); at k = 2 `((2, 1), (4, 1))`, shift range only and only for targets on a short sequence (both ends within 4 × `max_shift`; `params["widen_scope"] = "short_sequence"`) whose range does not reach both ends, so longer k = 2 sequences are never widened. An explicit sequence of levels applies as written to every target short of twins, at any k and sequence length (`params["widen_scope"] = "all"`). **k = 2 tolerance tail, opt-in:** `widen=hgsse.calibrate.WIDEN_K2_TOLERANCE_TAIL` (`((2, 1), (4, 1), (16, 2), (16, 4))`) finds 7.5–8 of 8 twins on short sequences with many invalid columns, but gave an anti-conservative aggregate p on real short-sequence data (HIVdb, plan §20.4: z_rank mean up to +0.66, 5 % rejection up to 18 %) and on rare-variant nulls (MLST, mitochondrial genomes) and the Pfam SH3_1 full phylogeny null, and a conservative one on the Pfam WW seed and protein phylogeny nulls (plan §21.8; rebased on reproducible phylogeny nulls 2026-12-19), so it is not the default (M7.6e); with it, use the twins for lambda-style rescaling (pooled lambda, `log10_p_twin`), not the aggregate p. `params["widen_tol_available"]`, `params["widen_tol_scope"]` (`"all"` or `"none"`) and `params["n_widen_tol"]` (targets whose twins came from a tolerance level) record whether a tolerance level was available and used. `None` / `False`: none. `True`: `((2, 1), (2, 2), (4, 4))`, which relaxes the MAF tolerance and biases the aggregate test at k ≥ 4 (M7.10; STATISTICS.md) |
| `ld_match`, `ld_tol` | opt-in matching on the LD inside the tuple (M7.10; default off): `"r2"` (mean pairwise r² within `ld_tol`, default 0.05) or `"margins"` (every within-unit pair's minor-allele-oriented correlation within `ld_tol`, default 0.1). Pairs are the site pairs inside each shifted unit; `ld_tol` is not widened. Adds `ld_target` / `ld_twin` (mean r²) to the result and `params["ld_pairs_per_target"]`. Not a null for hits inside LD (`validation/results/twins_ld.md`) |
| `shortfall` | `"keep"` (flag it), `"drop"` (complete targets only in the aggregate) or `"raise"`. Under both searches one `TwinShortfallWarning` per call reports a short outcome (at least 10 % of the targets short of `n_twins`, or a target with none) with the share short, the share with none, the median twins found and what to change (M7.12; before, `search="staged"` warned whenever the median target had fewer than `2 * n_twins` eligible shifts). `params["twins_per_target"]` (mean, quantiles, `n_short`, `n_no_twins`) is reported by both searches |
| `alternative`, `n_permutations` | aggregate p-value direction and Monte Carlo randomisation replicates |
| `selected` | `True` if the targets were selected by the statistic on this data. It is detected for hit lists, triggers a `TwinSelectionWarning` and sets the aggregate p-values to None. Pass `False` only for independently chosen targets. For a plain array with `selected=None` the provenance cannot be detected: the p-values are reported with a `TwinTargetsWarning` saying they assume pre-specified targets (`params["targets_prespecified"] = "assumed"`) |
| `strata`, `min_stratum_size`, `strata_score` | sample strata (labels, `SampleStrata` or a helper result): targets and twins are scored with the stratified statistic, as a stratified scan annotates its hits. `g2` holds `g2_common` (`"common"`) or the χ²₁-equivalent of `g2_sum` (`"sum"`: the χ²₁ value with the same p-value), so the pooled λ stays on the χ²₁ scale; unidentifiable = no informative stratum; `coinfo` / `parity` stay pooled. `params["strata"]` records them. `ScanResult.twins()` and `Hits.twins()` pass the scan's strata automatically (`strata=False`: unstratified twins). On a `complete_case` dataset each stratum's table is its complete-case table (`hgsse.complete_case.annotate_strata`, as in the stratified scan); `min_complete` is then not accepted (per-stratum complete counts are compared with `min_stratum_size`) |

**`TwinResult`** fields (arrays over the n targets):

- the targets: `target_columns`, `target_loci`, `target_score`, `target_g2`, `target_z`,
  `target_valid`, `target_unidentifiable`;
- the twins: `twin_columns` (n, n_twins, k; −1 for missing), `twin_shift` (n, n_twins,
  n_blocks), `twin_score`, `twin_g2`, `twin_z` (n, n_twins; NaN for missing);
- twin availability: `n_found`, `shortfall`, `widen_level`, `used`; geometry per target:
  `n_eligible`, `min_shift_used`, `min_shift_level` (−1 when `min_shift` was given),
  `max_shift_used`; with `ld_match`: `ld_target` (n,) and `ld_twin` (n, n_twins), mean
  pairwise r² inside the shifted units (None otherwise);
- per-target statistics: `twin_mean`, `twin_median`, `twin_sd`, `contrast`, `ratio`,
  `rank`, `emp_p` (≥ 1/(n+1)), `twin_lambda` (mean twin g2) and `log10_p_f` (F(1, n));
- `aggregate`, a dict: the **primary** test `z_rank` (also as `z`, `p`, `log10_p`;
  `primary="rank"`), the secondary `z_perm` and `z_paired`, `n_sets`, `sum_contrast`,
  `mean_contrast`, `se`, `sd_contrast`, `mean_rank_frac`, the matching `p_*` and
  `log10_p_*`, `p_perm_mc`, `valid` and `note`;
- `pooled`, a dict: `n`, `mean`, `median`, `q95`, `lambda_median`, `lambda_q95` and
  `lambda_mean` of the pooled twin g2;
- `params`, `selected`, `seconds`.

| method | returns |
|---|---|
| `summary()` | text summary |
| `to_dict()` | JSON-safe summary: parameters, counts, aggregate, pooled |
| `target_table()` | dict of per-target arrays |
| `to_arrow()`, `to_parquet(path)` | one row per target, with `to_dict()` as JSON metadata under `b"hgsse"` |
| `pooled_twin_g2()` | the pooled matched null |
| `pooled_lambda(quantile=0.95)` | `Q_q(pooled g2) / Q_q(χ²₁)` |
| `rescaled_log10_p(g2=None, quantile=0.95, clamp=True)` | χ²₁ tail at `g2 / pooled_lambda` |
| `pooled_empirical_log10_p(g2=None)` | empirical tail against the pooled twins |
| `hit_columns(n_evaluated=None)` | the columns that `Hits.twins` adds |

### Inflation by order: `structure_report`

```python
structure_report(ds, topology=None, ks=(2, 3, 4), *, strata=None, twins=True,
                 n_candidates=20000, n_twin_targets=2000, n_twins=8, scan=True,
                 max_scan_candidates=5e7, bonferroni_top_k=10000, exact=False,
                 min_stratum_size=None, tol=1.15, twin_kwargs=None, seed=0,
                 n_threads=None, device="auto", groups=None, relatedness=True,
                 relatedness_samples=600, relatedness_markers=3000,
                 expected_freq=None) -> StructureReport
```

For each order k and each labeling (`"none"` plus every entry of `strata`: labels, a helper
result, or a dict of named labelings): from a histogram scan of the design (if `scan` and
at most `max_scan_candidates` candidates) `lambda_gc`, `lambda_q95` and their `*_censored`
flags, the testable fraction and the Bonferroni count at 0.05 (`bonferroni_truncated` marks
a lower bound); from `n_candidates` random candidates the sample λ's, testable fraction,
`sample_mean_n_informative` and 5 % / 1 % / 0.1 % asymptotic rejection rates (`exact`:
also exact-p rates) of the stratified statistic; with `twins`, the pooled-twin λ_q95 of
`n_twin_targets` random targets scored with the same statistic (twins drawn with
`block_shift="independent"`, `exclude_targets=False`; `twin_kwargs` overrides), next to
the targets' own λ_q95. `topology`: None (default "unlinked" design: consecutive sites at
least the LD decay length apart, ~2·10⁶ candidates per k), a dict `{k: Topology}` or a
callable `k -> Topology`. Use a null design (sites beyond LD).

**Relatedness** (`relatedness=True`, `hgsse.calibrate.relatedness_check`): with `groups`
(family / pedigree / sibling-group labels, one per sample) the samples beyond one per group
are counted and flagged at ≥ 1 %; without labels, pairwise identity-by-state
(`hgsse.samples.relatedness`) on `relatedness_samples` random samples and
`relatedness_markers` evenly spaced valid columns flags an excess of high-identity pairs
(close relatives, duplicates) or low-identity pairs (complementary siblings, e.g. tetrad
spores) beyond 6 robust SDs of the bulk (≥ 3 pairs and > 10× the normal expectation), and,
with `expected_freq` (crosses: 0.5), an allele-frequency SD outside 0.7–1.5× the binomial
one. Population structure widens the bulk but does not make such a tail. A flag adds
`dedup` ("keep one sample per family") to the recommendation. `device` is passed to the
design scans (GPU λ's agree with the CPU's to the histogram tolerance).

`StructureReport` fields: `rows`, `twins` (lists of dicts), `design`, `recommendation`
(text), `treatments` (subset of `none`, `dedup`, `strata`, `twins`), `findings` (the
numbers behind it), `params`, `seconds`, `relatedness` (the check's dict); `to_dict()` (JSON-friendly), `table()`,
`summary()`, `print()`. The recommendation is a stated heuristic: `none` if λ_q95 ≤ `tol`
and the 5 % rate ≤ 7 % at every order; `dedup` for duplicate samples (≥ 1 % on 2,000
columns), a relatedness flag (above), or the relatedness signature (λ_gc inflated at even,
deflated at odd orders);
`strata` naming the labeling with the fewest strata that brings λ_q95 ≤ `tol` at every
order; `twins` when strata do not remove the inflation (or none were given) or the twins
differ from the targets by more than 25 % (regional effects).

`sample_candidates(topology, L, c, col_valid, n, seed=0)` → `(loci, columns, kind)`:
uniform random valid candidates (all of them if there are at most `n`).

---

## Two-stage hook (`hgsse.rescore`)

Fast scan first, then a model-based correction on the survivors (continuous ancestry,
weights, relatedness, phylogeny): the engine counts samples and cannot fit such models.

```python
res = hgsse.scan(ds, topo, top_k=100000, max_log10_p_bonf=0.0)   # generous survivors
pcs = hgsse.strata.principal_components(ds, 4, select="ld").scores
res.rescore(hgsse.rescore.logistic_kway(pcs), name="pc")          # or res.hits.rescore(ds, fn)
res.hits["pc_log10_p_bonf"]   # also pc_log10_p, pc_g2, pc_theta, pc_se, pc_converged
```

`rescore(hits, ds, fn, *, name="rescore", data=None, rows=None, n_tests=None,
batch_size=4096)` calls `fn(batch)` with a `RescoreBatch` per batch of survivors and adds
`{name}_log10_p`, `{name}_log10_p_bonf` (Bonferroni over `n_tests`, default the scan's
`n_evaluated`) and `{name}_<key>` for every other array `fn` returns (NaN / False / −1 for
rows not rescored); `rows` (mask or indices) restricts the rescored rows;
`meta["rescore"][name]` records the run. `Hits.rescore(ds, fn, **kw)` and
`ScanResult.rescore(fn, ds=None, **kw)` delegate to it.

`RescoreBatch`: `columns`, `loci` (n, k), `rows`, `table` (n, 2^k pooled cells), `values`
(M, U) uint8 sample values of the U distinct survivor columns in the original sample order
with `index` (n, k) into it (`sample_values(i)` → (M, k)), `strata` (the scan's stratum
codes or None), `data` (what you passed), `hits`; `k`, `M`. `fn` returns a dict with
`"log10_p"` (n,) and any other (n,) arrays.

`logistic_kway(covariates=None, *, interactions=True, degree=1, response=-1, max_iter=30,
tol=1e-9, ridge=1e-7, chunk=64, use_strata=False)` is the worked example: the k-way term
tested with continuous covariates by logistic regression of one site on the others (every
lower-order term a linear function of the covariates, one constant k-way term θ; the exact
conditional likelihood of that log-linear model). Returns `log10_p`, `g2` (LRT), `theta`,
`se`, `converged`, `n_params`. Without covariates it reproduces the scan's `g2`; with the
scan's strata as indicators (`use_strata=True`) at k = 2 it reproduces `g2_common`. Cost
about 2 ms per survivor at M = 6,400, k = 3, 4 covariates (batched NumPy Newton steps).

Bonferroni over all scanned candidates is valid for the two-stage procedure: only
survivors can be declared, so the declared set is a subset of `{rescored p ≤ α / n}`. A
true interaction that stage 1 misses is lost, so keep the survivor list generous.

---

## Synthetic data (`hgsse.synth`)

Every generator takes a seed or `numpy.random.Generator` and returns `(data, truth)`.
Binary data are `uint8 (M, L)`.

**Backgrounds.**

| function | generates |
|---|---|
| `binary_iid(M, L, maf=(0.05, 0.5), seed=None)` | independent sites |
| `binary_ld(M, L, maf=(0.05, 0.5), rho=0.5, seed=None, decay_length=None)` | first-order Markov chain along sites with exact marginal frequencies; lag-h correlation `rho**h`. No tuple of ≥ 3 sites has a k-way term, so g2 is null for all of them |
| `binary_mixture(M, L, K=2, fst=0.1, weights=None, maf=(0.05, 0.5), rho=0.0, seed=None)` | K populations with Balding–Nichols frequencies (inflation tests); `truth.extra` has `labels` and `pop_freq` |
| `binary_gradient(M, L, fst=0.2, maf=(0.05, 0.5), ancestry=None, seed=None)` | continuous ancestry cline: sample i has ancestry `a_i` (Uniform(0, 1) or given) and independent sites with frequency `(1−a_i) p0 + a_i p1` (Balding–Nichols end points); `truth.extra` has `ancestry` and `end_freq`. Coarse strata leave part of it |
| `dna_background(M, L, maf=(0.05, 0.5), rho=0.0, third_allele_rate=0.0, missing_rate=0.0, output="codes", ...)` | DNA alignment from a binary skeleton (`output="chars"` for characters) |

**Groups (contrast).**

| function | generates |
|---|---|
| `binary_groups_blocks(sizes, n_blocks, k, theta, *, maf=(0.1, 0.5), pair_sd=0.0, group_maf_shift=0.0, seed=None)` | samples of `len(sizes)` groups; sites in independent blocks of k consecutive sites, each block log-linear with k-way term `theta` per (group, block) (scalar, (G,), (n_blocks,) or (G, n_blocks)), per-group logit shifts `N(0, group_maf_shift)` of the site frequencies and per-group pairwise terms `N(0, pair_sd)`. Returns `(X, groups, truth)`; `truth` has `theta`, `probs`, `block_loci`, `sizes` |
| `block_loglinear_probs(k, theta, main, pair=None)` | the 2^k pattern probabilities of one block (θ on the engine's scale, `Σ_x s_x ln p(x)`) |

`draw_freqs` draws per-site frequencies, and `dna_codes_to_chars` converts DNA codes to
characters.

**Plants.** Both modify only the target site's column. They move the table of the chosen
sites to exactly `c + D·s`, so every lower-order margin among the chosen sites is
unchanged in-sample.

| function | effect |
|---|---|
| `plant_xor(X, loci, eps, rng=None, *, parity=0, target=None, eps_mode="absolute", on_infeasible="raise", inplace=False)` | parity holds in a fraction (1+eps)/2 of samples (`eps_mode="added"`: \|D\| = round(eps·M/2^k)); `parity="auto"` picks the side with room; `on_infeasible="clip"` plants the strongest feasible |
| `plant_loglinear(X, loci, lam, rng=None, *, target=None, inplace=False)` | sets the k-way log-linear coefficient to `lam` |

The returned `PlantTruth` has `loci`, `target`, `D`, `table_before`, `table_after`,
`requested` and `realized`.

**Decoys and benchmarks.**

| function | generates |
|---|---|
| `insert_decoy(X, start, size, flip_rate=0.02, ...)` | a noisy-copy clique: large co-information, no k-way term |
| `make_benchmark(M=1000, L=200, plants=(3,), eps=0.5, ...)` | LD background, decoy cliques and planted XORs, with `BenchmarkTruth` |
