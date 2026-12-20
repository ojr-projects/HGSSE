# Hard-Gap Sparse Substring Engine (HGSSE)

## Architecture Blueprint & Implementation Plan

**Target Audience:** Implementation Agent & Lead Architect
**Primary Hardware Target (Testbed):** NVIDIA GeForce RTX 4070 (Ada Lovelace, `sm_89`, 12 GB GDDR6X, 36 MB L2 Cache)

**Core Mission:** Build a reusable, GPU-accelerated statistical engine capable of extracting pure higher-order ($k$-way, $k \in [2, 6]$) sparse substring interactions from biological sequence datasets—specifically targeting the **Statistical-Computational Hard Gap** where standard marginal-screening heuristics (1-way/2-way pre-filtering) are mathematically blind.

## 1. Executive Summary & Design Philosophy

Most bioinformatics pipelines rely on marginal screening to avoid combinatorial explosion. While fast, this guarantees blindness to pure higher-order epistasis, multi-site regulatory logic, and parity-like (XOR) dependencies that leave zero 1-way or 2-way footprint.

This engine is designed as a **core foundational component** (a high-throughput "telescope") that downstream bioinformatics tools can invoke via a clean API. It operates on four core pillars:

1. **Hardware-First Bit-Packing:** Maps low-alphabet sequences directly to `uint64_t` bit-vectors on GPU silicon, replacing floating-point contingency tables with bitwise `AND` and hardware `POPCNT` instructions.

2. **Local Fast Möbius Transform (FMT):** Applies exact Möbius inversion over each candidate's $2^k$ subset lattice in GPU registers to strip away all lower-order ($1, \dots, k-1$) confounding and isolate pure $k$-way interaction information.

3. **Unified Combinatorial Geometry:** Replaces rigid $k$-way brute force with a continuous, tunable budget parameterized by order ($k$), total span ($W$), max inner gap ($g_{\max}$), and split-width block topologies (e.g., `2+2`, `3+1`).

4. **Pre-Flight Auto-Tuner & Alphabet Reduction:** Automatically profiles incoming datasets in seconds—evaluating sample size, alphabet cardinality, and 2-way linkage decay—to recommend Pareto-optimal scan profiles and alphabet encodings before committing GPU hours.

## 2. High-Level System Architecture

```
+-----------------------------------------------------------------------------+
|                        DOWNSTREAM BIOINFORMATICS TOOLS                      |
|         (Epistasis Scanners, Motif Finders, Distillation Pipelines)         |
+--------------------------------------+--------------------------------------+
                                       | Python / C++ SDK
+--------------------------------------v--------------------------------------+
| 1. INGESTION & ALPHABET REDUCTION MODULE                                    |
|    - Input: Aligned sequences / SNP matrices (M samples x N sites)          |
|    - Modes: Native | Destructive Collapse (MAF, R/Y, S/W) | Lossless 1-Hot  |
|    - Output: Padded Structure-of-Arrays (SoA) uint64_t Bit-Matrix           |
+--------------------------------------+--------------------------------------+
                                       |
+--------------------------------------v--------------------------------------+
| 2. PRE-FLIGHT AUTO-TUNER (10-Second Diagnostic Pass)                        |
|    - Measures: Effective N (entropy/MAF), M/|Σ|^k power ceiling,            |
|                2-way r^2 correlation decay curve vs. distance d             |
|    - Outputs: Portfolio of Pareto-optimal Scan Profiles (JSON/Struct)       |
+--------------------------------------+--------------------------------------+
                                       | Selected Profile(s)
+--------------------------------------v--------------------------------------+
| 3. UNIFIED TOPOLOGY COMPILER & WORK SCHEDULER                               |
|    - Translates (k, W, g_max, split_blocks) into GPU thread-block tiles     |
|    - Enforces same-site exclusion (for lossless one-hot encodings)          |
+--------------------------------------+--------------------------------------+
                                       | Tile Work Queue
+--------------------------------------v--------------------------------------+
| 4. GPU CORE ENGINE (CUDA 12+ / sm_89 Target)                                |
|    [Stage A] Bitwise AND + __popcll() -> Joint Contingency Counts           |
|    [Stage B] Register-Level Fast Möbius Transform (FMT) -> Pure k-way Score |
|    [Stage C] Warp-Level Thresholding -> Streaming Top-K Heap                |
+--------------------------------------+--------------------------------------+
                                       | Candidate Tail
+--------------------------------------v--------------------------------------+
| 5. STATISTICAL CALIBRATION & DISTILLATION EXPORT                            |
|    - Block-permutation / knockoff null calibration (FDR / FWER)             |
|    - Exports Arrow/Parquet Atlas of verified Hard-Gap hits                  |
+-----------------------------------------------------------------------------+

```

## 3. Alphabet Reduction Strategy (Destructive vs. Lossless)

For a $k$-way interaction over an alphabet $\Sigma$, the contingency table contains $\vert{}\Sigma\vert{}^k$ cells.

* For **binary** ($\vert{}\Sigma\vert{}=2$) at $k=5$: $2^5 = 32$ cells.

* For **DNA** ($\vert{}\Sigma\vert{}=4$) at $k=5$: $4^5 = 1,024$ cells.

* For **Proteins** ($\vert{}\Sigma\vert{}=20$) at $k=3$: $20^3 = 8,000$ cells.

Alphabet reduction is therefore **both a statistical necessity and a hardware multiplier**. It must be exposed as an **explicit user parameter** *and* integrated into the **Pre-Flight Auto-Tuner** as an automated recommendation when $M / \vert{}\Sigma\vert{}^k$ falls below the statistical power floor.

### 3.1 Destructive (Lossy) Collapsing $\rightarrow$ Binary ($\vert{}\Sigma\vert{} \to 2$)

Collapses symbols into two biologically meaningful classes, maximizing statistical power per cell ($M / 2^k$) and enabling 1-bit-per-sample GPU kernels.

| Mode | Mapping | Best Biological Use Case | 
| ----- | ----- | ----- | 
| **`major_minor`** | Most frequent allele $\to 0$; all others $\to 1$ | Population genetics, GWAS, biallelic SNP epistasis, viral escape mutations. | 
| **`purine_pyrimidine` (`R/Y`)** | `{A, G}` $\to 0$; `{C, T/U}` $\to 1$ | Deep evolutionary phylogenetics (filters out fast-mutating transitions to isolate structural transversions). | 
| **`strong_weak` (`S/W`)** | `{G, C}` $\to 0$; `{A, T/U}` $\to 1$ | DNA/RNA secondary structure, thermal stability, promoter melting, GC-content coupling. | 
| **`amino_keto` (`M/K`)** | `{A, C}` $\to 0$; `{G, T/U}` $\to 1$ | Hydrogen-bond donor/acceptor geometry in transcription factor binding sites. | 
| **`physicochemical`** | Custom 2-class protein map (e.g., Hydrophobic vs. Polar, Charged vs. Neutral) | Protein domain co-evolution and 3D contact epistasis where $\vert{}\Sigma\vert{}=20$ is intractable. | 

### 3.2 Lossless Binary Reduction

Preserves 100% of the original sequence information while still leveraging pure binary `AND`/`POPCNT` GPU kernels.

1. **One-Hot Indicator Expansion (`lossless_onehot`):**

   * Each site $i$ with alphabet $\vert{}\Sigma\vert{}$ is expanded into $\vert{}\Sigma\vert{} - 1$ (or $\vert{}\Sigma\vert{}$) binary indicator bit-vectors (e.g., `site_i_is_A`, `site_i_is_C`, `site_i_is_G`).

   * *Note (December 2026):* the encoding is lossless as a whole, but each indicator tested on its own is "letter a versus the rest", a merge at any site with three or more letters; k >= 3 tests on one-hot channels inherit the merge artefact (docs/investigations/onehot_collapse.md, docs/STATISTICS.md "One-hot channels are merges too").

   * **Biological Use Case:** Multi-allelic loci or motif discovery where a *specific* nucleotide combination (e.g., `A` at pos 1 + `G` at pos 5 + `T` at pos 12) drives the interaction, without needing to populate all $4^k$ cells simultaneously.

   * **Engine Constraint:** The Topology Compiler must tag each binary channel with its `parent_site_id` and **forbid** evaluating tuples that contain two channels from the same `parent_site_id` (which are trivially mutually exclusive).

2. **Bit-Plane Decomposition (`lossless_bitplane`):**

   * Encodes 4-letter DNA into 2 orthogonal bit-planes per site (e.g., Plane 0 = `R/Y`, Plane 1 = `M/K`).

   * **GPU Advantage:** A full $4^k$ contingency table can be assembled directly via bitwise `AND` across the two bit-planes without branching, keeping memory footprints minimal ($2M$ bits per site).

### 3.3 Auto-Tuner Integration

The Auto-Tuner evaluates the dataset's sample size $M$ and native alphabet $\vert{}\Sigma\vert{}$:

* If `alphabet_mode == "auto"`:

  * For any requested order $k$, check if $M / \vert{}\Sigma\vert{}^k \ge 5.0$ (the minimum cell-density floor).

  * If native $\vert{}\Sigma\vert{}$ fails the floor, the Auto-Tuner automatically proposes `major_minor` (if site minor-allele frequencies are skewed) or `lossless_onehot` (if sites are genuinely multi-allelic) and flags the exact power gain in the pre-flight report.

## 4. Unified Scan Geometry & Combinatorial Compiler

Rather than hardcoding separate algorithms for 3-way vs. 4-way scans, the engine uses a **Unified Scan Topology** defined by four parameters:

* $k$ **(Order):** Number of interacting sites ($k \in \{2, 3, 4, 5, 6\}$).

* $W$ **(Total Span):** Maximum distance from the first site to the last ($i_k - i_1 \le W$).

* $g_{\max}$ **(Max Inner Gap):** Maximum allowed distance between any two adjacent sites ($i_{m+1} - i_m \le g_{\max}$).

* $B$ **(Block / Split-Width Partition):** Partitioning $k$ sites into tightly coupled local blocks separated by unbounded (or wide) long-range gaps.

### Supported Topology Presets

1. **Dense Sliding Window (`window`):**

   * $i_k - i_1 \le W$.

   * Candidate count: $C \approx N \binom{W-1}{k-1}$.

   * *Use case:* Smoothly sweeps from tight high-order motifs ($k=6, W=10 \implies 1.26 \times 10^6$ candidates) to wide low-order domains ($k=3, W=200 \implies 1.97 \times 10^8$ candidates).

2. **Split-Width Blocks (`split`):**

   * Defined by a tuple of block sizes and inner widths, e.g., `2+2` with inner width $w=20$: two pairs $(i_1, i_2)$ and $(i_3, i_4)$ where $i_2 - i_1 \le w$ and $i_4 - i_3 \le w$, but $i_3 - i_2$ is unbounded (up to $N$).

   * Candidate count for `2+2`: $C \approx \frac{N^2 w^2}{2}$ (for $N=10{,}000, w=20 \implies 2 \times 10^{10}$ candidates—minutes on an RTX 4070).

   * Generalizes to `3+1`, `2+2+1`, etc., for long-range 3D-contact or pathway-level epistasis.

3. **Dilated / Multi-Scale (`dilated`):**

   * Dense scan for $W \le W_{\text{local}}$, followed by strided shells for long-range scanning.

## 5. The Pre-Flight Auto-Tuner

Before launching heavy GPU kernels, the Auto-Tuner runs a lightweight diagnostic pass (< 10 seconds on CPU/GPU) to characterize the dataset and output a **Pareto-Optimal Scan Portfolio**.

### 5.1 Diagnostic Metrics Extracted

1. **Effective Site Count (**$N_{\text{eff}}$**):** Filters out monomorphic or near-constant sites below a configurable entropy/MAF threshold (default $\text{MAF} < 0.05$).

2. **Statistical Power Ceiling:** Computes $d_{\text{cell}}(k, \vert{}\Sigma\vert{}) = \frac{M}{\vert{}\Sigma\vert{}^k}$. Flags any $(k, \vert{}\Sigma\vert{})$ with $d_{\text{cell}} < 5$ as statistically underpowered (finite-sample noise dominates Möbius residuals).

3. **2-Way Correlation Decay Curve (**$r^2(d)$**):** Samples pairwise $r^2$ across lag distances $d \in [1, 2000]$ to find the dataset's **natural linkage decay length (**$L_{\text{LD}}$**)**—the distance where $r^2(d)$ drops to background noise.

4. **Multiple-Testing Floor:** Estimates the minimum detectable interaction information $I_{\min}(C, M)$ required to clear Bonferroni/FDR correction given candidate count $C$ and sample size $M$.

### 5.2 Auto-Tuner Output (Scan Portfolio)

Given a user-supplied **GPU Time Budget** (e.g., `budget_minutes = 15`) and measured device throughput ($T$ evaluations/sec, calibrated on the local RTX 4070), the Auto-Tuner solves for 3–4 concrete profiles:

```
{
  "dataset_summary": {
    "M_samples": 2000,
    "N_raw": 10000,
    "N_effective": 8420,
    "native_alphabet": 4,
    "recommended_alphabet_mode": "major_minor",
    "linkage_decay_length": 45
  },
  "recommended_profiles": [
    {
      "name": "Deep_Local_Motif",
      "topology": "window",
      "k": 5, "W": 18, "g_max": 6,
      "alphabet_mode": "major_minor",
      "candidates": 258000000,
      "samples_per_cell": 62.5,
      "est_gpu_seconds": 1.2
    },
    {
      "name": "Mesoscale_Domain",
      "topology": "window",
      "k": 4, "W": 120, "g_max": 50,
      "alphabet_mode": "major_minor",
      "candidates": 2360000000,
      "samples_per_cell": 125.0,
      "est_gpu_seconds": 11.8
    },
    {
      "name": "Long_Range_Split_2plus2",
      "topology": "split",
      "blocks": [2, 2], "inner_w": 20,
      "alphabet_mode": "major_minor",
      "candidates": 14100000000,
      "samples_per_cell": 125.0,
      "est_gpu_seconds": 70.5
    }
  ]
}

```

## 6. Core GPU Engine Specification

### 6.1 Memory Layout (Bit-Packed SoA — Tuned for RTX 4070 L2 Cache)

Let $M$ be the number of samples and $W_{64} = \lceil M / 64 \rceil$ be the number of `uint64_t` words per site.

* Store the dataset as a contiguous 2D array `uint64_t bit_matrix[N_eff][W_64]` (padded so $W_{64}$ is a multiple of 4 for coalesced 128-bit `uint4` vectorized loads).

* **RTX 4070 Cache Fit:** The RTX 4070 features a large **36 MB L2 cache**. For `N_eff = 10,000` and `M = 4,096` ($W_{64} = 64$), the entire bit-packed dataset occupies only **5.12 MB**—meaning the entire dataset stays 100% resident in L2 cache, eliminating DRAM bandwidth bottlenecks even for wide `2+2` random-access scans.

### 6.2 Stage A: Bitwise Contingency Table Construction

For a binary $k$-tuple of sites $(s_1, \dots, s_k)$:

* Instead of computing all $2^k$ cells with $k$-way `AND`s from scratch, use a **prefix-tree register reuse** strategy:

  * Outer loops fix $(s_1, \dots, s_{k-2})$ and precompute the intermediate bit-vectors (`v1 & v2`, `v1 & ~v2`, etc.) in shared memory or registers.

  * Innermost loop streams $s_k$, computing `popc(prefix & v_k)` and `popc(prefix & ~v_k)` using hardware `__popcll()`.

  * **Optimization:** Since `popc(prefix & ~v_k) = popc(prefix) - popc(prefix & v_k)`, you only need to compute **half** of the `POPCNT` operations; the remaining cells are recovered by simple integer subtraction.

### 6.3 Stage B: Local Fast Möbius Transform (FMT)

Once the $2^k$ joint counts $c_x$ ($x \in \{0,1\}^k$) are in registers, normalize to empirical probabilities $p_x = c_x / M$.

To isolate the **pure** $k$**-way Interaction Information** $I(S)$ (stripping out all $1, \dots, k-1$ lower-order effects):

1. Compute the marginal entropies $H(T)$ for all $2^k - 1$ non-empty subsets $T \subseteq \{1, \dots, k\}$.

   * *Fast Marginalization:* Obtain all subset marginal counts via a **Sum-Over-Subsets (SOS) DP / Fast Möbius Transform** over the $2^k$ count array in $k \cdot 2^k$ register additions (e.g., 64 ops for $k=4$).

2. Apply the Möbius inversion formula:
   

   $$
   I(S) = \sum_{\emptyset \neq T \subseteq S} (-1)^{\vert{}T\vert{}-1} H(T)
   $$

   
   *(Note: Use fast GPU intrinsic `__log2f()` with a small epsilon guard for zero-count cells, or optionally support a **Higher-Order Cumulant / Walsh-Hadamard Parity** mode that avoids logarithms entirely for 3–5x higher throughput during initial screening.)*

### 6.4 Stage C: Warp-Level Streaming Top-$K$ Sink

* Never write all $C$ scores to global memory.

* Maintain a dynamic threshold $\tau$ (initialized from the Auto-Tuner's statistical floor).

* Only threads with $\vert{}I(S)\vert{} > \tau$ perform a warp-aggregated atomic append (`__ballot_sync` + single `atomicAdd` per warp) to a global candidate buffer.

## 7. Statistical Calibration & Confounding Control

Scanning $10^9\text{–}10^{11}$ candidates guarantees extreme-value false positives unless calibrated against a realistic null:

1. **Fast Null Calibration (Block Permutations):**

   * Run the exact same GPU scan on $R$ null datasets (e.g., $R = 5\text{–}10$ when $C$ is massive, pooling the null tail distribution across all $C$ tests).

   * **Crucial Biological Detail:** Do *not* use naive independent column shuffling, which destroys local linkage disequilibrium (LD) and makes the null too easy to beat. Use **circular shift / block permutations** that preserve local 1-way and 2-way correlation structure while breaking pure higher-order dependencies.

2. **Empirical FDR Estimation:**

   * Compare the observed tail count above threshold $\tau$ against the mean null tail count to compute exact empirical False Discovery Rate (eFDR) for every exported hit.

3. **Distillation Hooks:**

   * Export verified hits (indices, pure $I(S)$, marginal entropies, eFDR, and underlying $2^k$ contingency table) to **Apache Parquet**. Downstream tools can ingest this atlas to train fast polynomial-time surrogates or inspect biological manifold structure.

## 8. Proposed Tech Stack & SDK Interface

* **Core Engine:** C++20 + CUDA 12+ targeting `sm_89` (RTX 4070 primary testbed; portable to `sm_80`/`sm_90`), with a clean CPU OpenMP/AVX-512 fallback for unit testing and small datasets.

* **Python Bindings:** `nanobind` or `pybind11` exposing zero-copy NumPy/PyTorch/Arrow buffer ingestion.

* **Output Format:** Apache Arrow / Parquet for seamless integration with Polars, Pandas, and bioinformatics ecosystems.

### Target Python API Sketch

```
import hgsse

# 1. Load & bit-pack dataset
ds = hgsse.Dataset.from_numpy(
    seq_matrix,                  # shape (M, N)
    alphabet="DNA",
    reduction="auto",            # "auto", "major_minor", "R/Y", "lossless_onehot", etc.
    min_maf=0.05
)

# 2. Run 10-second Pre-Flight Auto-Tuner
portfolio = hgsse.auto_tune(ds, gpu_budget_minutes=15)
portfolio.print_summary()

# 3. Execute a recommended profile (or custom topology)
hits = hgsse.scan(
    ds,
    profile=portfolio["Long_Range_Split_2plus2"],
    metric="interaction_info",   # or "walsh_parity" for ultra-fast screening
    null_permutations=5,
    top_k=50_000
)

# 4. Export verified Hard-Gap Atlas
hits.to_parquet("hard_gap_atlas.parquet")

```

## 9. Phased Implementation Roadmap (For the Agent)

Execute in strict phases. Do not proceed to the next phase until all verification gates pass.

### Phase 1: Exact CPU Reference & Synthetic Hard-Gap Benchmark

* **Deliverables:**

  * Implement `Dataset` bit-packing (`uint64_t` SoA) and all alphabet reduction modes (`major_minor`, `R/Y`, `S/W`, `M/K`, `lossless_onehot`).

  * Implement exact CPU reference for $k$-way contingency counting + local FMT Interaction Information for $k \in \{2, 3, 4, 5, 6\}$.

  * Build a **Synthetic Hard-Gap Generator** that plants pure $k$-way XOR signals (zero 1-way and 2-way mutual information) into noisy binary/DNA matrices.

* **Verification Gate:** Confirm 100% recovery of planted 3-way, 4-way, and 5-way XORs with exact numerical agreement against brute-force Python (`scipy`/`itertools`) to $10^{-6}$ tolerance.

### Phase 2: Bit-Packed GPU Kernel + Register-Level FMT (`sm_89` / RTX 4070)

* **Deliverables:**

  * Implement CUDA kernels compiled for `sm_89` (`window` topology, $k=3, 4$) using `uint4` vectorized loads, prefix-tree register reuse, `__popcll()`, and register-level FMT.

  * Implement warp-aggregated Top-$K$ candidate buffer.

* **Verification Gate:** Bit-for-bit identical Top-$K$ hits compared to Phase 1 CPU reference; benchmark throughput on the RTX 4070 (target: $\ge 10^8\text{–}5\times 10^8$ 4-way evaluations/sec for $M \le 4096$, keeping the bit-matrix resident in the 36 MB L2 cache).

### Phase 3: Unified Topology Compiler (`split` & General $k \in [2,6]$)

* **Deliverables:**

  * Generalize GPU tile scheduler to support arbitrary $k \in [2, 6]$, $g_{\max}$, and `split` block topologies (`2+2`, `3+1`).

  * Enforce `parent_site_id` exclusion in the scheduler for `lossless_onehot` mode.

* **Verification Gate:** Plant a long-range `2+2` XOR across $N=10,000$ sites ($w=15$, outer gap $= 6,000$) and verify recovery in under 2 minutes on the RTX 4070.

### Phase 4: Pre-Flight Auto-Tuner & Null Calibration

* **Deliverables:**

  * Implement fast 2-way $r^2(d)$ decay estimator, $N_{\text{eff}}$ MAF filter, and $M/\vert{}\Sigma\vert{}^k$ power-floor evaluator.

  * Implement the Pareto portfolio solver outputting JSON profiles.

  * Implement block-permutation null calibration and eFDR scoring.

* **Verification Gate:** Verify that the Auto-Tuner correctly switches from native DNA to `major_minor` when $M=1,000, k=5$, and that eFDR remains calibrated ($\le 5\%$ false positives) on pure LD-correlated null datasets.

### Phase 5: Python SDK & Documentation

* **Deliverables:**

  * Wrap C++/CUDA core with `nanobind`, add Parquet export, and write end-to-end integration tests and API docs.