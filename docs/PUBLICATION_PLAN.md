# HGSSE publication plan (skeleton)

Status: draft outline, 2026-12-19. Nothing in sections 4–6 has been run yet.

## 1. Message

Detecting k-way interactions in sequence data is limited by a hard gap: the number of
candidate substrings grows combinatorially with order and reach, while the power of each
test falls as the 2^k table thins. HGSSE is a general engine that makes this gap explicit:
given a dataset and a compute budget, it reports which part of the test surface is
testable and powered, scans it, and controls error over what it scanned.

The headline result is the map of that surface across data types, not a list of hits.
New effects passing the q threshold are a bonus section.

## 2. Claims and what supports each

| Claim | Support today | Still needed |
|---|---|---|
| The statistic is calibrated where we say it is | Validation suite, 21 regimes (`validation/results/SUMMARY.md`) | Keep current |
| A budget translates into a measured test surface | Allocator, testable-fraction pre-flight | Budget sweep (section 4) |
| Same family of test as existing tools, comparable results | None | Head-to-head comparisons (section 5) |
| Known effects are recovered | HIV resistance pairs, pairwise protein contacts | Positive controls per data type |
| New effects are found | None | Discovery runs (section 6) |

Wording to avoid until supported: "performs the majority of their tests", "general"
without the stated limits.

## 3. Stated limits (go in the paper, not only the docs)

- Within-LD window hits are haplotype structure, not interactions.
- Alignment phylogeny has no adequate null in the engine.
- On selected libraries g2 measures the selection; use the group contrast.
- Higher orders are often unpowered at any reach; extra budget buys reach, not orders.
- Relatedness and duplicates need de-duplication.

## 4. The surface map (primary result)

- Datasets: list by data type (human variation, pathogen genomes, protein families, deep
  mutational scans, SELEX). To be chosen by the owner.
- For each dataset and each budget (to be fixed in advance, e.g. three levels): orders
  powered, reach, candidates testable, where the gap closes.
- Exact nulls and positive controls run alongside every dataset.
- Pre-specification: datasets, budgets, strata, thresholds and the reporting template are
  fixed and committed before any discovery run.

## 5. Comparisons with existing tools

- Two or three tools on their home ground (a pairwise epistasis scanner, a higher-order
  method, a co-evolution method). To be chosen.
- Report agreement on shared tests, calibration on shared nulls, run time.

## 6. Discovery runs (bonus result)

- Same pre-specified plan as section 4, read for q-passing effects.
- Any reported effect needs an orthogonal check (replicate dataset, structure, literature).
- Error control covers one plan per dataset. Re-running the same data at a higher budget
  is sequential testing and needs its own correction or a held-out confirmation.

## 7. Compute

- One RTX 4070 handles plain and stratified scans; contrast, complete-case counting,
  permutation nulls and exact-p annotation are CPU-bound today.
- A 128-core machine for a few days is roughly 9,000 core-hours; real-data work so far is
  tens of core-hours, sized for validation gates rather than discovery.

## 8. Open decisions for the owner

- Dataset list and budget levels.
- Which tools to compare against.
- What counts as an orthogonal check per data type.
- Venue and whether the surface map alone is the paper if no new effects turn up.

## 9. Engineering that should land first

- Contrast on the GPU and exact p beyond two unstratified groups (M9c, in progress).
- Corrected phylogeny nulls (in progress).
- Outcome of the statistical audit: full Tarone, top-K ranking, sparse strata (in progress).
- Complete-case and permutation nulls on the GPU (queued).