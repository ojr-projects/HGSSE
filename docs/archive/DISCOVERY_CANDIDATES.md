# Discovery candidates (archived shortlist)

Archived 2026-12-19. Not a plan and not pre-registered. This is the reviewed remainder of a
brainstorm on where HGSSE might find something in public data that other tools would not.
Nothing here has been run, and no data were downloaded for it.

**How to read it.** The repo references and the power arithmetic were checked against the
code and results files. The literature claims, accession numbers, library sizes and licences
were **not** checked and must be verified before any of this is used. "Detectable effect"
means the smallest k-way log-linear interaction |θ| detectable at about 80% power after
Bonferroni correction; no candidate has an estimate of how large the real effect is likely to
be, so none of these has known odds of success.

The three runs already planned (yeast cross three-way search, binding-site reads at k = 3–4,
stratified Arabidopsis/rice search) are not listed as candidates; section 2 holds suggestions
for them.

## 1. Where the engine has an edge

A candidate is worth considering only when all of these hold:

1. **Rows are independent trials**, not tips of one phylogeny: separately synthesised
   molecules, single molecules read one at a time, independent meioses, independent tumours.
2. **Per-genotype regression is impossible or there is no phenotype.** Where every genotype is
   measured many times with a continuous score, regression on the complete library wins
   (M13). The engine's ground is sequence spaces far larger than the sample, or genotype
   tables with no outcome column at all.
3. **Group membership is a physical partition, not a threshold on a continuous score.** With
   two competing outcomes per molecule (for example two splice sites), the contrast equals a
   sum of logits of the outcome probability, so synthesis bias in the input library cancels
   and an additive model on the logit scale gives exactly zero interaction.
4. **The rarest cell is populated**: rows per group × f^k of at least 15–30, where f is the
   channel frequency.
5. **Positions are anchored** to a fixed biological coordinate. A motif that slides between
   offsets manufactures k-way terms (`validation/results/selex.md`).
6. **Row-level heterogeneity can be stratified out**, using strata built from information
   outside the tested sites (see the caveat in section 3).

## 2. Suggestions for the planned runs

**Yeast three-way search**

- Thresholding a trait with strong single-locus and pairwise effects manufactures three-way
  contrast hits (`higher_order_controls.md`: 102 false positives on the additive-plus-pairwise
  control at a median split). Before calling a hit, fit an additive-plus-pairwise model to the
  continuous trait, simulate matched traits from it, and require hits to exceed that null.
- Thin the 28,220 markers to roughly 4,000 recombination blocks (drop adjacent markers with
  r² > 0.98). That cuts the triples from 3.7 × 10¹² to about 10¹⁰.
- Report cross-chromosome triples separately so within-chromosome echoes do not dominate.

**Binding-site reads**

- Scan the lowest protein concentrations first. Under saturating binding, an additive binding
  energy hits a ceiling and produces negative interaction terms; well below saturation an
  additive energy gives zero interaction.
- `selex_exdhox_slattery2011` (on disk, not yet used by any validation script) allows a
  paralog-versus-paralog contrast. Both libraries share the same input bias and the common
  half-site, so shared lower-order structure cancels.
- Stem scans: purine/pyrimidine coding with `split((2,2))` and `split((3,3))` tests for
  base-paired flanks that k-mer tables cannot span.

**Arabidopsis and rice**

- Prefer genuinely binary traits (the disease-resistance responses) over median splits of
  continuous ones.
- Prune markers within strata to a few thousand and use `tarone="full"`; on panels of 199 and
  413 lines almost all unpruned triples are untestable.

## 3. Candidates kept

Order is by cost to try, cheapest first. Effect sizes are from the original document unless
marked "rechecked".

| # | Candidate | Data | Scan | Detectable effect | Status |
|---|---|---|---|---|---|
| A | Random 50-nt 5′ UTRs, light versus heavy polysome fractions (Sample 2019, `GSE114002`) | 326,033 + 351,575 constructs, on disk in `random_library_mpra` | k = 4 `split((2,2))` one-hot; k = 6 stems in purine/pyrimidine coding | 0.64 at k = 4; 0.88 for stems | **On disk** |
| B | Cross-chromosome genotype combinations missing from surviving yeast spores, no phenotype | 4,390 segregants on disk; 99,950 in Nguyen Ba 2022 (Dryad, needs a manual download) | k = 3–4 on thinned markers, tuples on distinct chromosomes only | 100k panel: 0.17 at k = 3, 0.37 at k = 4 (rechecked). On-disk panel: about 0.8 at k = 3 | **Pilot on disk** |
| C | Random mini-gene splicing, proximal versus distal site (Rosenberg 2015, `GSE70899`) | stated as ~2 M constructs × 50 nt | k = 4 `split((2,2))`; k = 6 stems | 0.26 at k = 4, 0.48 for stems, if the library is 2 M (rechecked) | Needs fetching |
| D | Random 3′ UTR polyadenylation, proximal versus distal (Bogard 2019, `GSE113849`) | >3 M constructs, 12 scaffolds | k = 4–5 `split`; k = 6 stems; library as strata | 0.22 at k = 4, 0.52 at k = 5 | Needs fetching |
| E | Single-molecule chromatin footprinting (Sönmezer 2021, `E-MTAB-9033`) | ~50,000 reads per amplicon, binary protected/accessible | k = 3–4 per amplicon, no phenotype | 0.27 at k = 3, 0.60 at k = 4 | Needs fetching |
| F | Single-molecule RNA chemical probing with and without ligand (`GSE182552`, `GSE131506`) | ~10⁶ reads per RNA | k = 3; k = 4 `split((2,2))` | 0.49 at k = 3, 1.8 at k = 4 | Needs fetching |
| G | Single-molecule tRNA modifications (`GSE152621`, `PRJEB55684`) | ~2 × 10⁵ reads per tRNA, 10–20 sites | k = 3–5, complete-case | 0.55 at k = 3, 1.6 at k = 4 (contrast) | Needs fetching |
| H | Random 40-nt enhancers, RNA versus plasmid input (Sahu 2022, `GSE180153`) | ~4 M reads | k = 4–5 `split` | 0.18 at k = 4 | Needs fetching |
| I | Three-gene co-mutation across tumours (`msk_met_2021`) | 25,775 tumours × ~400 genes | k = 3 with strata and `tarone="full"` | 0.85 for common drivers, about 2 otherwise | Needs fetching |

Notes that qualify the table:

- **A.** The original also proposed a k = 6 one-hot test for an upstream start codon with an
  in-frame stop. Its own arithmetic needs |θ| ≈ 3.5 per library (2.4 pooled), an odds ratio
  of 11–30×, which is probably more than the effect; treat it as an underpowered control,
  not a headline. The column layout of the on-disk files has not been inspected.
- **A, C, D, H.** The published neural networks for these libraries already model high-order
  structure and predict well. What the engine would add is a named term with a test and a
  p-value. Each needs a null simulated from a fitted lower-order model on the same
  constructs, and one read drawn per construct (or per-row weights, see section 5).
- **B.** The 100k genotypes are believed to be imputed from very low-coverage sequencing;
  check what that does to cell counts before trusting them. Selection markers and escaped
  diploids will produce large artificial hits on the chromosomes carrying them and must be
  masked. An earlier small run (561 de-duplicated segregants, `validation/results/yeast.md`)
  found nothing at k = 3.
- **C.** The 5′ splice-site library may be about 265,000 constructs rather than 2 M; if so
  the detectable effect is about 2.7× larger. Constructs with a new splice site created inside
  the random region must be removed.
- **D.** Never pool the 12 scaffolds without library strata.
- **E.** Three sites inside one nucleosome footprint co-vary trivially; require tested sites
  to sit in separate footprints. Bait-capture loci have far fewer reads than amplicons.
- **F.** A global two-state fold switch produces terms at every order; hits must exceed a
  null simulated from the fitted mixture model. Keep tested sites at least 4 nt apart.
- **Strata caveat (F, I, and the dropped antibody candidate).** Stratifying rows by a count
  that includes the tested sites (modifications per read, mutations per tumour) itself
  induces dependence among those sites. Build strata from sites outside the scan, or size the
  artefact by simulation first.

## 4. Candidates dropped

- **Antibody repertoires versus out-of-frame alleles.** The idea (independent clones from one
  germline gene, with unselected alleles as the control) is good, but the proposed design
  used amino-acid coding on out-of-frame sequences and strata that include the tested sites.
  It needs redesigning at nucleotide level before it is a candidate.
- **Single-read m6A clusters.** Assumed 12–25 candidate sites per 200-nt window; the motif
  occurs about 3–4 times in 200 nt by chance, so there are few or no triples to test.
- **Long-read splicing coordination, sorted T-cell receptor repertoires, ribosome-collision
  sites, maize family panel.** All rated low by the original: too few rows per test, or prior
  work on the same data already found little beyond single-site effects.

## 5. Engine additions the candidates would want

None of these is planned.

1. **Distinct-segment filter.** An optional per-site segment label so that tuples sharing a
   segment (chromosome, arm) are skipped and not counted as tested. Small; helps B, I and two
   planned runs.
2. **Lower-order null helper.** Fit an additive (or additive-plus-pairwise) logistic model to
   the group labels, simulate labels from it on the same rows, rerun the scan, and report
   each hit's excess. Helps A, C, D, H and two planned runs.
3. **Per-row weights or multiplicities** (plan §19.2, deferred). Resample averaging is
   unstable at k = 4 (`gb1_contrast.md`, Jaccard 0.34–0.39); count data at k = 4–6 would need
   this.
4. **Full Tarone for two-group contrasts.** The original argued the bound has the same form
   as the M12 one; plausible, not proven.
5. **Complete-case counting on the GPU.** Already listed as deferred.

## 6. Data that would need requesting

Processed count tables in preference to raw reads. Whether processed tables exist for E and F
is unknown.

| Candidate | Source |
|---|---|
| A (modified-RNA extension only) | GEO `GSE114002`, samples `GSM3130437`–`GSM3130440` |
| B | Dryad `doi:10.5061/dryad.1rn8pk0vd` (automated downloads from Dryad were blocked before); code at GitHub `arturrc/bbqtl_inference` |
| C | GitHub `Alex-Rosenberg/cell-2015` (`data_gz/`), GEO `GSE70899`; repository licence unknown |
| D | GEO `GSE113849`, GitHub `johli/aparent` |
| E | ArrayExpress `E-MTAB-9033` |
| F | GEO `GSE182552`, `GSE131506` |
