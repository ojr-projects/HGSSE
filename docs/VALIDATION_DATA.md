# Validation data registry

Real datasets and tools available on the owner's machine for validating HGSSE, what each one
is for, and which validation script uses it. Read this before writing or extending anything
under `validation/`.

## Rules

- Every path outside this repository is a **read-only external input**. Never modify, move or
  write anything in those directories. Do not fetch any other data.
- Cached slices go under `validation/cache/` (gitignored). Keep them small. Never commit raw or
  extracted data; commit scripts, JSON records and write-ups only.
- The scripts `hivdb.py`, `gb1.py`, `selex_replicates.py`, `hgdp_batch.py`, `gb1_contrast.py`,
  `selex_contrast.py` and `hivdb_twins.py` were written in a
  separate session with a different model class, because automated agents on the default model
  were stopped by its biology safeguards when given this task. They follow the same
  conventions and were reviewed here (safe I/O, quick modes reproduce the stored JSON).
- `validation/run_all.py` runs any subset of the scripts (quick or full) and regenerates
  `validation/results/SUMMARY.md`, the cross-regime summary, from the JSON files
  (`--summary-only` rebuilds it without running anything; `--summary-only --summary-quick`,
  or `--summary-quick` alone, builds `SUMMARY.quick.md` from the quick JSON).
- Each validation script is self-contained (own loader, `--device cpu|cuda`, `--quick`, fixed
  seeds), rebuilds its cache from the raw path when missing, and regenerates
  `validation/results/<name>.{json,md}`. Every number in a write-up comes from its JSON.
- "Status" below: **used** = a committed script already reads it; **planned** = assigned to a
  stage in `docs/IMPLEMENTATION_PLAN.md` §16; **banked** = available, not yet assigned.

Path prefixes used below:

| Prefix | Path |
|---|---|
| `MAGE` | `/home/oliver/code/Multicollis-maximalis/scratch/cld823_comp_susie_panel/data/mage` |
| `YEAST` | `/home/oliver/code/Multicollis-maximalis/scratch/09_scalefree_me/dev` |
| `MSA` | `/home/oliver/code/Atlasafari/scratch/02_sequence_anatomy/w2_foldswitch/e3_msas` |
| `FS` | `/home/oliver/code/Atlasafari/scratch/02_sequence_anatomy/opus_investigates/04_w2_foldswitch_e3_rescue` |
| `SELEX` | `/home/oliver/data/selex` |
| `ATLAS` | `/home/oliver/data/weft_shared/exploratory_atlas` |
| `EXTRAS` | `/home/oliver/data/hgsse_val_extras` |
| `HGDP` | `/home/oliver/code/weft-repair/scratch/p3a_germline` |

## 1. Human haplotypes: LD, ancestry, relatedness, batch

### 1.1 1000 Genomes 30× phased, chr21 and chr22 — used (`validation/human_ld.py`, `validation/human_strata.py`, `validation/twins.py`, `validation/allocator.py`)
- `MAGE/chr21.phased.vcf.gz`, `MAGE/chr22.phased.vcf.gz`: 3,202 diploid individuals = 6,404
  binary haplotypes, `GT` phased. No `.tbi` index: stream a contiguous window and stop early.
- `MAGE/MAGE_Geuvadis_GTEx_AFGR.top_PCs.txt.gz`: super-population labels and PCs for 1,372
  individuals (AFR 558, EUR 421, EAS 141, SAS 139, AMR 113).
- `MAGE/sample.metadata.MAGE.v1.0.txt`: 26-population labels for 731 individuals.
- **Role:** real LD with and without continental structure on identical SNPs; cross-chromosome
  tuples (chr21 × chr22) are the real null within one ancestry.

### 1.2 1000 Genomes pedigree — used (`validation/human_strata.py`, `validation/twins.py`, `validation/allocator.py`)
- `EXTRAS/20130606_g1k_3202_samples_ped_population.txt`: 3,202 rows matching the VCFs 1:1;
  2,590 unrelated founders (`FatherID=0, MotherID=0`), 612 offspring; AFR 893, EUR 633,
  SAS 601, EAS 585, AMR 490. Gives super-population labels for **all** samples.
- **Role:** separate relatedness (even-order excess, odd-order deficit) from ancestry: founders
  vs all 6,404 haplotypes vs single-ancestry founders; test deduplication against strata.
  Supersedes the 1,372-sample label file for strata.

### 1.3 HGDP whole genomes, chr21 — used (`validation/hgdp_missing.py`, `validation/hgdp_batch.py`, `validation/twins.py` Q4e replication)
- `HGDP/hgdp_wgs.20190516.full.chr21.vcf.gz` (4.9 GB): 929 genomes, **unphased**, with real
  `./.` missing calls, 54 populations. Stream a slice.
- `EXTRAS/hgdp_wgs.20190516.metadata.txt`: 929 rows matching the VCF 1:1; `library_type`
  (PCR 169, PCRfree 760), `source` (sanger 801, sgdp 120, meyer2012 8), `coverage`,
  `population`, `region`. 40 populations contain both PCR and PCR-free samples.
- **Roles:** (a) technical-batch strata on real genotypes (`library_type`, `source`) with
  population held fixed; (b) real genotype missingness for `missing=` policies and
  `complete_case`; (c) independent replication cohort: targets discovered on 1000 Genomes
  founders, tested with the twins aggregate on matching SNPs here.
- **Encoding note:** genotypes are unphased diploid (0/1/2), not haplotypes. Decide and record
  the encoding (for example one-hot over genotype classes, or carrier indicator). Check sample
  IDs for overlap with 1000 Genomes before calling it independent.

### 1.4 Coalescent haplotype null — used (`validation/coalescent.py`, `validation/twins.py` Q3)
- `msprime 1.4.5` and `stdpopsim 0.3.0` are installed in the repo's `.venv`.
- **Role:** neutral haplotypes with realistic recombination (hotspots, block structure), single
  and multi-population (Out-of-Africa, symmetric migration), zero epistasis. Tests whether
  neutral haplotype blocks alone explain the replicable k ≥ 3 terms seen in dense
  within-ancestry windows, and gives a structured null with LD inside blocks (the synthetic
  mixtures in `hgsse.synth` have none, which is why they understated k = 3–4 inflation).

## 2. Yeast BY×RM cross: recombination LD, relatedness with ground truth

### 2.1 Genotypes — used (`validation/yeast.py`)
- `YEAST/dev_geno.bin`: row-major `int8` in {−1, +1}, shape (2110, 28220), no missing.
  `X = (np.fromfile(path, dtype=np.int8).reshape(2110, 28220) == 1).astype(np.uint8)`
- `YEAST/dev_markers.tsv` (`idx, name, chr, pos, gcoord`; 16 chromosomes),
  `YEAST/pruned_markers.tsv` (435 LD-pruned marker indices).
- **Role:** extreme recombination LD with no population structure; cross-chromosome tuples are
  a near-exact null.

### 2.2 True tetrad IDs — used (`validation/yeast.py`, `validation/twins.py`)
- `YEAST/dev_pheno.tsv`, column `family_id`, 2,110 rows aligned 1:1 with `dev_geno.bin`;
  561 tetrads (456 of size 4, 86 of size 3, 9 of size 2, 10 of size 1).
- **Role:** ground truth for the relatedness diagnostic and for one-per-family deduplication
  and family strata. Replaces the identity-threshold sibling groups (1,073 inferred groups) in
  the current report.

### 2.3 Full 4,390-segregant panel — used (`validation/yeast_k3.py`, M16)
- Source (read-only): `PUB/yeast_byxrm_bloom2015/{genotypes,cross,phenotypes,pheno_raw}.RData`
  and `tetrad.chart` (a gzipped RData file despite its name). `yeast_k3.py` copies them to
  `validation/cache/yeast_full/rdata/` (gitignored, SHA-256 recorded), writes its own R
  script to `validation/cache/yeast_full/rscript/export.R` and runs
  `Rscript --vanilla export.R <rdata> <export>` from that directory (R 4.6.2,
  `~/.local/opt/micromamba/root/envs/hgsse-r`); the script only `load()`s the objects and
  writes plain files to `validation/cache/yeast_full/export/`. Nothing from the archives is
  sourced. Conversion takes ~10 s.
- `genotypes.RData`: `gdata`, numeric matrix 4,390 × 28,220 in {−1, +1}, **no missing
  values** (61,942,996 × +1, 61,942,804 × −1); exported as `geno.bin` (uint8, row-major,
  1 = +1 = RM). Marker names and order are identical to `dev_markers.tsv`, so marker indices
  (and the published `bloom2015_int.txt` indices) carry over unchanged. No missing-genotype
  handling is needed (`missing="complete_case"` not used; it would also force the CPU).
- `cross.RData`: R/qtl `riself` cross, same 28,220 markers in 16 chromosome blocks, no
  missing genotypes; `cross$pheno` (4,390 × 20; R made the names syntactic,
  `X1_E6.Berbamine_1` = `1_E6-Berbamine_1`) is the per-segregant trait value, equal to the
  mean of the non-missing replicate measurements of `pheno_raw` for all 20 traits.
- `phenotypes.RData` and `pheno_raw.RData` both hold the list `pheno_raw` (identical content,
  different bytes): per trait and segregant the replicate measurements (two slots, four for
  YPD); e.g. Ethanol 3,121 segregants with two measurements, 1,140 with one, 129 missing;
  Lactate and Lactose are mostly single measurements.
- `tetrad.chart`: 4,390 × 1,171 indicator matrix (rows in genotype order, one 1 per row):
  1,171 tetrads (945 of size 4, 180 of size 3, 24 of size 2, 22 of size 1).
- **Correspondence with §2.1 / §2.2 (checked on every run):** the 2,110 development
  segregants are present by name with identical genotypes and identical trait values
  (max |Δ| 5·10⁻¹⁰, same missing pattern); their 561 `family_id`s coincide with tetrads of the
  chart, and **no tetrad is split** between the development half and the remaining 2,280
  segregants (610 tetrads). The remainder is therefore a clean, pre-specified replication
  half (the published pair list, however, was fitted on all 4,390).

## 3. Protein alignments: gaps, phylogeny, contacts

### 3.1 Fold-switch MSAs — used (`validation/msa.py`)
- `MSA/w2_e3_dev_manifest.tsv` and 32 `.a3m` files in `MSA/`. Strip lowercase insertion
  characters to get match columns equal to `query_len`; `-` is a gap.
- Main four: `fs_fam_3uyi_3uyi` (19,917 × 337, 20.2 % gaps), `fs_fam_4aal_4aan`
  (16,449 × 341, 27.3 %), `fs_fam_1miq_1qs8` (9,349 × 329, 31.5 %), `fs_fam_4cmq_4zt0`
  (3,434 × 1,369, 59.3 %).
- **Role:** gap artefacts, missing-data policies, complete-case counting, protein reductions,
  phylogenetic inflation, clade strata.

### 3.2 Contact maps and structures — used (`validation/msa_phylo.py`, `validation/twins.py` Q4d)
- `FS/contacts/fs_fam_{3uyi,4aal,1miq,4cmq}.fold{1,2}.contacts.tsv`: columns `i, j, dist`,
  0-indexed within each family's `query_len`; 630–2,208 contacts per fold. Two folds per family.
- `FS/cif/*.cif.gz`: the structures.
- **Roles:** (a) pre-specified target set for the twins aggregate test (contacting pairs, and
  triples forming 3-D cliques), chosen independently of the statistic; (b) k = 2 contact
  precision and recall of hit lists; k = 3 clique plausibility against phylogenetic background.

### 3.3 Tree builder and phylogeny-aware simulator — used (`validation/msa_phylo.py`, `validation/twins_external.py`, `validation/twins_k3_exception.py`)
- `/home/oliver/micromamba/envs/phylo/bin/FastTree` (FastTree 2.2.0, single-threaded binary,
  run with `-seed 314159`). Not `FastTreeMP`: with several OpenMP threads it returns a
  different tree from run to run on the same alignment, so the nulls could not be rebuilt
  from an empty cache (plan, "Reproducible phylogeny nulls", 2026-12-19).
- `/home/oliver/micromamba/envs/phylo/bin/iqtree3` (IQ-TREE 3.1.4, `--alisim`), one thread
  (`-nt 1`) and an explicit `--seed` for model fits and simulations: with several threads the
  fitted parameters and the simulated alignments change run to run (AliSim alone is
  reproducible at a fixed thread count, but its output depends on that count), and a fit
  without `--seed` changes the fitted branch lengths. The result JSONs record the SHA-256 of
  every tree and simulated alignment.
- **AliSim ignores the gamma shape after a C-series mixture** (IQ-TREE 3.1.4): C20 is defined
  as `POISSON+G+FMIX{...}` with its own +G (α = 1), which wins over a `+G4{α}` written after
  it, so `LG+C20+G4{α}` simulates α = 1 for every α (byte-identical output). The C20 nulls
  are therefore spelled `LG+G4{α}+C20` (`msa_phylo.c20_model`), which uses the given α and is
  byte-identical to `LG+C20+R4{…}` with the discrete-gamma rates; `run_alisim` refuses a +G
  after a C-series mixture. Evidence: `validation/repro/repro_c20_gamma.py`,
  `validation/results/repro_c20_gamma.md`; plan, "Corrected C20 rate variation in phylogeny
  nulls" (2026-12-19). `+I` is honoured with C20; the non-mixture models (`LG+F{…}+G4`,
  `GTR+F+I+G4`, `GTR+F+G4`) were never affected.
- **Role:** infer a tree on a cleaned alignment (or subsample), then simulate uncoupled
  sequences down that tree (`-m LG+G4`, or empirical frequencies; reimpose the real gap pattern
  where needed). This is the phylogeny-aware null the MSA report lacked: it says how much of
  the inflation on cleaned alignments is phylogeny, and whether clade strata remove it.

### 3.4 HIV drug-resistance isolates (Stanford HIVdb) — used (`validation/hivdb.py`, `validation/hivdb_twins.py`)
- `EXTRAS/HIVdb_PI_DataSet.txt` (2,171 isolates, `P1..P99`, 8 protease-inhibitor fold changes,
  `CompMutList`; D30N 114, N88D 124, both 95)
- `EXTRAS/HIVdb_NRTI_DataSet.txt` (1,867 isolates, `P1..P240`; M41L 725, T215Y 635, both 563)
- `EXTRAS/HIVdb_NNRTI_DataSet.txt` (2,272 isolates, `P1..P318`)
- **Encoding (important):** in the `P*` columns `-` means "matches the subtype-B consensus
  amino acid", **not** a gap. `.` means unsequenced (missing). Multi-letter tokens (`IV`, `AP`)
  are mixed Sanger calls. Map `-` to a valid non-mutant symbol before ingestion; decide and
  record how mixtures are handled.
- **Role:** hardest regime: strong clonal and subtype phylogeny plus textbook epistatic pairs
  and triples (D30N+N88D, M41L+T215Y+L210W, G48V+I54V+V82A) as positive controls.

## 4. Sequencing libraries

### 4.1 HT-SELEX — used (`validation/selex.py`, `validation/selex_replicates.py`, `validation/selex_contrast.py`, `validation/twins.py`)
- `SELEX/<TF_DIR>/{fg.fa, bg.fa, truth.json}`, about 218 directories. Fixed-length gapless
  DNA; `fg.fa` selected reads, `bg.fa` unselected library reads, `truth.json` consensus/PWMs.
- Used so far: `ALX3_TGCAAG20NGA_AE`, `ATF7_TGGGCG30NCGT_AI`, `BARHL2_TCCAGT40NGAC_AI`.
- Cycle 4 vs cycle 6 (18 TFs), for example `HNF4A_TGACAG20NGA_AF` vs `HNF4A_TCCGTG40NTGC_AI`;
  `NR2F1_TCTGAC20NGA_AE` vs `NR2F1_TCTGAC30NAGG_AI`; `ELK1_TCGGAA20NAGT_AG` and
  `ELK1_TGAGTG20NTGA_AG` vs `ELK1_TAGCAG30NACT_AI`.
- Independent same-cycle libraries (44 TFs), for example `GBX2_TCCCGA20NGCC_Y` vs
  `GBX2_TGATTT20NGA_AE`; `HEY2_TCGATC20NGA_Y` vs `HEY2_TCTCAA20NGA_AF`;
  `ERG_TCTACA20NCAG_AG` vs `ERG_TGCAAG20NAAC_AG`.
- **Roles:** clean real-sequencing null (background reads); PCR-duplicate inflation;
  replicate libraries and cycles separate amplification jackpots from binding couplings
  (a coupling should replicate across independent libraries after deduplication); motif
  positions as a pre-specified twins target set.

## 5. Complete combinatorial libraries with published epistasis

### 5.1 CH65, eqFP611, *Tetrahymena* — used (`validation/epistasis.py`, `validation/higher_order_controls.py`)
- `ATLAS/ch65/CH65.csv` (2^16 genotypes; `MA90_log10Kd`, `SI06_log10Kd`, `G189E_log10Kd`) and
  `ATLAS/ch65/CH65_{MA90,SI06,G189E}_3order_biochem.txt` (published third-order terms).
  **Sub-library note (`CH65_SI06`):** `CH65_SI06_3order_biochem.txt` was fit on the 2^15
  sub-library where `N176H` (site 11, 0-indexed 10) `== 1` (13.5 % at floor −6 vs 82.8 % when
  `== 0`), with the remaining 15 sites indexed `1..15` (`r = 0.9984` against `8 × WH₃`);
  because order 3 is the highest order of the published model, `biochem_3 == 8 × stat_3` on a
  complete binary grid.
- `ATLAS/eqfp611/Poelwijk2019.csv` (2^13 genotypes + fitness).
- `ATLAS/tetrahymena/Soo2021_30C.csv`, `Soo2021_37C.csv` (4^8 sequences + fitness).
- **Role:** positive controls; complete libraries are exact nulls, selected subsets carry
  interactions. Note that g2 on a phenotype-selected set measures the selection, so every
  analysis needs the additive-model control used in the script.

### 5.2 GB1 four-site library (Wu et al. 2016) — used (`validation/gb1.py`, `validation/gb1_contrast.py`)
- `EXTRAS/GB1_Wu2016.tsv`: 149,361 of 20^4 variants; columns `Variants` (4-letter strings),
  `HD`, `Count input`, `Count selected`, `Fitness` (0 to 8.762; wild type `VDGV` = 1).
- **Role:** first positive control for `alphabet="protein"` with `onehot` against known
  higher-order epistasis. The library is incomplete (149,361 of 160,000), so the unselected
  set is not an exact null; measure it.

## 7. Datasets gathered for the twins tolerance question (2026-12-18)

Gathered to test whether loosening the twins' frequency match biases the aggregate test up or
down by data type or by k (plan §21.6–21.7). Prefix `TW` = `/home/oliver/data/hgsse_twins_data`;
`TW/MANIFEST.md` lists every file with its source URL, sha256, licence and citation. All
downloaded 2026-12-18; original files unmodified (read gz/xz in place; extract nothing there).
"Status" here: **used** = read by a committed script (part 1: `validation/twins_external.py`;
part 2: `validation/twins_external_pathogen.py`, run in a separate session). Results and the
consolidated reading: plan §21.7 and §21.8, STATISTICS.md ("The k = 3 tolerance exception is
empirical"), `validation/results/twins_external{,_pathogen}.md`.

### 7.1 Nextstrain SARS-CoV-2 open global build — used (`validation/twins_external_pathogen.py`)
- `TW/nextstrain_sarscov2_open/{aligned.fasta.xz, metadata.tsv.xz, ncov_open_global_all-time.json}`
  (Nextstrain `ncov/open/global`, GenBank-only; sequences public domain, workflow outputs
  CC-BY 4.0).
- 5,123 genomes × 29,903 nt (Wuhan-Hu-1 coordinates); slices spike RBD (669 nt) and ORF8
  (366 nt); 67 % of genome positions constant; 56 Nextstrain clades, 462 Pango lineages,
  99 countries; Auspice tree with 3,049 tips.
- **Null offered:** simulation down the Nextstrain tree; clade / lineage strata. Real viral
  phylogeny between HIVdb and simulated protein nulls.
- **Used as:** RBD nt and aa (permutation globally and within clade, simulation down the
  Nextstrain tree; k = 2 tail and k = 3 levels both testable, k = 3 twins scarce: 0.01–0.86
  of 8). **ORF8 could not test the question:** its 5 valid columns have MAF 0.013–0.045, all
  within `maf_tol` of one another, so no target ever needs a tolerance level.

### 7.2 Pfam PF00018 SH3_1 — used (`validation/twins_external.py`)
- `TW/pfam_sh3_1/{PF00018.full.sto.gz, PF00018.seed.sto.gz, PF00018.tree}` (Pfam 39.0, CC0).
- Full: 232,414 rows (67,146 unique match-state rows), 48 match columns (Stockholm width
  387); seed: 55 rows, 56 columns; seed Newick tree with branch lengths (55 tips).
- **Null offered:** AliSim down a FastTree tree of a subsample of the full alignment; AliSim
  down the published seed tree.

### 7.3 Pfam PF00595 PDZ — used (`validation/twins_external.py`)
- `TW/pfam_pdz/{PF00595.full.sto.gz, PF00595.seed.sto.gz, PF00595.tree}` (Pfam 39.0, CC0).
- Full: 430,832 rows, 81 match columns (width 637), no column below 1 % MAF; seed: 44 rows,
  110 columns; seed tree 44 tips.
- **Null offered:** as 7.2.

### 7.4 Pfam PF00397 WW — used (`validation/twins_external.py`)
- `TW/pfam_ww/{PF00397.full.sto.gz, PF00397.seed.sto.gz, PF00397.tree}` (Pfam 39.0, CC0).
- Full: 75,902 rows, 31 match columns (width 77); seed: 404 rows, 39 columns; seed tree 404
  tips.
- **Null offered:** as 7.2. Shortest domain with a usable seed tree.

### 7.5 Pfam PF00096 zf-C2H2 — used (`validation/twins_external.py`)
- `TW/pfam_zf_c2h2/{PF00096.full.sto.gz, PF00096.seed.sto.gz, PF00096.tree}` (Pfam 39.0, CC0).
- Full: 2,914,606 rows (943,349 unique match-state rows; tandem repeats), 23 match columns
  (width 106), 4 of 23 columns below 1 % MAF; seed: 151 rows, 31 columns; seed tree 151 tips.
- **Null offered:** as 7.2.

### 7.6 Pfam 39.0 seed-tree archive — used (indirectly, `validation/twins_external.py`)
- `TW/pfam_seed_trees/{trees.tgz, Pfam.version.gz}` (CC0): Newick seed trees of all 53,275
  Pfam-A families. The four trees of 7.2–7.5 were extracted from it into their directories.
- **Null offered:** a published tree for any further Pfam family.

### 7.7 avGFP random-mutagenesis library (Sarkisyan et al. 2016) — used (`validation/twins_external.py`)
- `TW/avgfp_sarkisyan2016/{genotypes.tsv, amino_acid_genotypes_to_brightness.tsv,
  nucleotide_genotypes_to_brightness.tsv, barcodes_to_brightness.tsv,
  avGFP_reference_sequence.fa}` (figshare 10.6084/m9.figshare.3102154, CC-BY 4.0).
- `genotypes.tsv`: 302,998 PacBio barcodes of the unselected library (254,275 distinct
  amino-acid genotypes), mutations as `SK1M:SV148A` lists against the 238-residue reference;
  every position > 96 % wild type (mutation frequency ≤ 0.04). Brightness tables: 54,025
  amino-acid genotypes, bimodal `medianBrightness`.
- **Null offered:** the unselected library as a near-null (residual per-clone mutation-count
  dispersion and barcodes sharing a genotype); within-site permutation as an exact null;
  bright subsets as a selection contrast.

### 7.8 SARS-CoV-2 RBD deep mutational scan (Starr et al. 2020) — surveyed, cannot test (`validation/twins_external_pathogen.py`)
- `TW/sarscov2_rbd_dms_starr2020/{codon_variant_table.csv, variant_counts.csv, LICENSE.md}`
  (jbloomlab/SARS-CoV-2-RBD_DMS, BSD-3-Clause).
- 195,081 SARS-CoV-2 RBD barcoded variants (lib1, lib2) × 201 residues, every site 96–99.9 %
  wild type; `variant_counts.csv` (1.3 GB) has 68 FACS-bin count columns per variant.
- **Null offered:** two unselected pre-sort libraries (replicates); FACS bins as selection.
- **Could not test the question** (lib1, lib2, lib1 permuted, selected bin 4): every valid
  column has MAF 0.005–0.042, so all columns lie within `maf_tol` = 0.1 of one another and the
  tolerance levels are never used (0 % at both orders; the same reason as avGFP, 7.7).

### 7.9 MalariaGEN Pf7 pfcrt / csp / kelch13 — used (`validation/twins_external_pathogen.py`; csp and pfcrt)
- `TW/malariagen_pf7_pfcrt_csp/Pf7_*.txt` (Zenodo 10.5281/zenodo.18711720, CC-BY 4.0).
- `pfcrt` 12,389 single-haplotype rows × 424 aa (84 % constant), `csp` 11,260 × 121 aa
  (72 % constant); 16,203 QC-pass samples, 10 populations, 33 countries, 29 years, F_WS.
- **Null offered:** population / country / year strata; tree inference. Closest non-viral
  counterpart to HIVdb (short, mostly invariant, drug selection).
- **Used as:** csp aa / nt and pfcrt aa / nt, permutation globally and within population.
  k = 2 testable everywhere; at k = 3 pfcrt has almost no twins (≤ 0.02 of 8 per target), so
  the pfcrt k = 3 designs either could not test it (within population, real) or are
  degenerate (fewer than 5 used targets per set). kelch13 was not used.

### 7.10 CRyPTIC M. tuberculosis release June 2022 — used (`validation/twins_external_pathogen.py`; rpoB at k = 2 only)
- `TW/cryptic_mtb_release2022/{GENOMES.csv.gz, MUTATIONS_GPI.csv.gz, MYKROBE_LINEAGE.csv.gz,
  UKMYC_PHENOTYPES.csv.gz, ...}` (CC-BY 4.0). Long-format variant calls against H37Rv.
- 15,228 GPI isolates; `rpoB` 1,172 aa (35 % constant), `katG` 740 aa (33 %); Mykrobe
  lineages, 25 sites, 13-drug MICs.
- **Null offered:** lineage / site strata; tree inference.
- **Used as:** rpoB binary (any change), permutation globally, within lineage, within site;
  k = 2 only. **Could not test:** rpoB at k = 3 (no k = 3 twins: 0.00 of 8 per target) and
  katG at both orders (11 valid columns at `min_maf` 0.001, three quarters with MAF ≤ 0.003, so
  few targets have twins and none needs a tolerance level; at `min_maf` 0.005 only 2 valid
  columns remain).

### 7.11 PubMLST Neisseria 7-locus MLST — used (`validation/twins_external.py`)
- `TW/pubmlst_neisseria_mlst/{abcZ,adk,aroE,fumC,gdh,pdhC,pgm}.fas, profiles.csv` (PubMLST
  scheme 1, CC-BY 4.0).
- 1,036–1,397 unique alleles per locus, 433–501 nt at the modal length (a few alleles with
  indels at other lengths); 5–32 % constant positions; `profiles.csv` 18,487 STs with clonal
  complexes. Unique allele types, not isolate-weighted; several Neisseria species share them.
- **Null offered:** AliSim down a tree inferred per locus; clonal-complex strata via ST
  profiles.

### 7.12 1000 Genomes phase 3 chrMT — used (`validation/twins_external.py`)
- `TW/1000g_phase3_chrmt/{ALL.chrMT.phase3_callmom-v0_4.20130502.genotypes.vcf.gz,
  integrated_call_samples_v3.20130502.ALL.panel}` (open access).
- 2,534 haploid samples in the VCF (2,503 of them in the 2,504-sample panel), 3,892 records
  (121 with a multi-base REF), 16,569 nt; 76.5 % of positions constant, median MAF of the
  variable ones 0.001; 5 super-populations, 26 populations.
- **Null offered:** within-site permutation inside super-populations; simulation down an
  inferred mtDNA tree (no recombination).

## 8. What each open question should use

| Question | Data |
|---|---|
| Does structure inflation survive strata? | 1.1 + 1.2 (founders, super-population strata) |
| Relatedness vs ancestry | 1.2 (founders vs all), 2.2 (tetrads) |
| Technical batch as strata | 1.3 (`library_type`, `source`) |
| Are dense-window k ≥ 3 terms neutral haplotype structure? | 1.4 vs 1.1 |
| Gap artefacts, complete-case | 3.1; real genotype missingness 1.3; HIV `.` 3.4 |
| Phylogeny vs co-evolution on alignments | 3.3 null, 3.2 contacts, clade strata on 3.1 |
| Twins aggregate on pre-specified targets | 3.2 contacts; 4.1 motif positions; 1.1 → 1.3 replication |
| PCR jackpots vs binding couplings | 4.1 replicates and cycles |
| One-hot protein positive control | 5.2, 3.4 |
| Hardest combined regime | 3.4 |
| Is the k = 3 twins tolerance exception safe? (`validation/twins_k3_exception.py`) | short segments of 1.1 and 1.4, 1.3 permuted, 3.1 + 3.3 phylogeny nulls; surveyed and unable to test it: 2.1, 4.1, 5.1 |
| Does the direction of the tolerance bias follow data type or k? (`validation/twins_external.py`, part 1; `validation/twins_external_pathogen.py`, part 2; plan §21.8) | 7.2–7.6, 7.11, 7.12, 7.1 (RBD), 7.9 (csp, pfcrt), 7.10 (rpoB, k = 2); surveyed and unable to test it: 7.7 (avGFP, every MAF ≤ 0.04), 7.8 (RBD DMS, every MAF ≤ 0.042), 7.1 ORF8 (MAF span 0.031), 7.10 katG (too few twins, no tolerance use) |

## 9. Datasets and comparator software gathered for the publication (2026-12-19)

Gathered by the dataset-hunter process into `PUB = /home/oliver/data/hgsse_pub_data/`
(13.9 GB, read-only; `PUB/MANIFEST.md` has sizes, checksums, licences and citations).
Section A (except `extra_combinatorial_landscapes` and `steroid_dbd_thornton`) is now **used**
by `validation/higher_order_controls.py` (M13; results in
`validation/results/higher_order_controls{,.quick}.{json,md}`); of Sections B and F, `validation/head_to_head.py` (M14) uses the
items listed below; the rest is unused. Purpose: head-to-head comparisons with existing tools and positive controls where
interactions of order ≥ 3 were measured in the lab (`docs/PUBLICATION_PLAN.md`). Comparator
software is downloaded source only; treat every archive as untrusted and build in an
isolated scratch directory.

**M13 Section A usage notes (`validation/higher_order_controls.py`):**
- `cr9114_cr6261_phillips2021`: `CR9114_H1` (65,094/2^16 finite, `H1_5order_stat.txt`),
  `CR9114_H3` (sliced to the exact 2^13 = 8,192 sub-library where sites 4, 9, 10 `== 1`,
  `r = 1.000000`, max diff `2.7e-15` vs `H3_4order_stat.txt`), `CR6261_H1` (1,887/2^11) and
  `CR6261_H9` (1,842/2^11, `*_4order_stat.txt`). Secondary `*_biochem.txt` comparisons confirm
  the statistical (±1) basis aligns better below the top order.
- `omicron_rbd_moulana2022`: `Omicron_ACE2` (complete 32,768 = 2^15, `ACE2_5order_stat.txt`,
  `ACE2_5order_biochem.txt`).
- `trna_domingo2018`: `.RData` truth files could not be read (`Rscript`, `rdata`, `pyreadr`
  absent); fitness was recomputed from `tRNA_Phylo_varcounts.tab` following R script 001 and
  order ≤ 4 statistical truth was fit on the most complete 2^10 biallelic cube (955/1,024).
- `splice5_wong2018`: `psi_9nt.txt` (`brca2_9nt`, `smn1_9nt`; pos 4 fixed `G`, 8 variable nt
  collapsed to binary `R/Y`: `C/U=1, A/G=0`). Note: values in `psi_9nt.txt` contain extreme
  outliers > 1 (99th pct 94.3 / 118.0, max 166.5 / 263.5; 4,133 / 11,995 rows > 1), which
  drive low linear R² (0.06–0.07) and negative Spearman ρ against WH cell-mean truth.
- `fas_exon6_baeza2019`: `Centurion2019.csv` (3,072 = 3 × 2^10; 10 biallelic sites with
  pos-1 `{C, G, T}` treated as 3 replicates per genotype for exact WH truth and SE).
- `fola_dhfr_papkou2023`: `fitness_data_science_papkou2023.tsv` (261,332 of 4^9, collapsed
  to 9-site binary `R/Y`; exact WH truth computed on 512 cell means with propagated SE).
- `tem1_weinreich2006`: `Weinreich2006Tan2011_Weinreich2006.csv` (32 = 2^5); documents the
  `min_group_size=20` floor (contrast rejected cleanly with `ValueError`) and small-M power.

**M14 usage (`validation/head_to_head.py`):** `gametes_benchmarks` (all six sets),
`yeast_byxrm_bloom2015/yeast-epistasis-paper-master.tar.gz` (only `data/bloom2015_int.txt`,
the published QTL–QTL list; genotypes and traits are read from §2.1 / §2.2, whose
`dev_pheno.tsv` is byte-identical to the copy here), and the comparator archives
`tool_plink`, `tool_bitepi` (built), `tool_mpi3snp`, `tool_fiuncho`, `tool_snpint_gpu`,
`tool_gametes` (could not be built offline; reasons in the M14 log of
`docs/IMPLEMENTATION_PLAN.md`).

| Section | Directories | For |
|---|---|---|
| A. Measured higher-order epistasis | `cr9114_cr6261_phillips2021`, `omicron_rbd_moulana2022`, `fola_dhfr_papkou2023`, `trna_domingo2018`, `splice5_wong2018`, `tem1_weinreich2006`, `fas_exon6_baeza2019`, `extra_combinatorial_landscapes`, `steroid_dbd_thornton` (scripts only) | k ≥ 3 positive controls (with §5) |
| B. Exhaustive epistasis scanners | `yeast_byxrm_bloom2015` (20 traits matching §2 genotypes, published interaction list), `gametes_benchmarks` (planted pure epistasis, orders 2–3), `arabidopsis_atwell2010`, `rice_44k_zhao2011`, `drosophila_dgrp2` | MPI3SNP, BitEpi, Fiuncho, SNPInt-GPU, PLINK |
| C. Significant pattern mining | `casmap_benchmarks`, `fastcmh_benchmarks`, `lamp_benchmarks` | CASMAP, FastCMH, LAMP |
| D. Binding-site and splice-site dependencies | `rbns_encode_rbfox2`, `selex_ctcf_max_jolma2013`, `selex_exdhox_slattery2011`, `inmode_slim_tffm_datasets`, `maxentscan_memset`, `random_library_mpra` | Slim / InMoDe, TFFM, ProBound, MaxEntScan |
| E. Pairwise co-evolution | `psicov_contact_bench` (15 Pfam families with structures; 4 with full alignments) | plmDCA, GREMLIN, CCMpred, EVcouplings |
| F. Software | `tool_*` (22 directories) | — |

- **Files that came from the WEFT project** (owner ruling 2026-12-19): the data tables
  `splice5_wong2018/{psi_9nt.txt, ratios_9nt_ss_locus.txt}` and
  `maxentscan_memset/{score5_matrix.txt, score3_matrix.txt, chr7_chr9_{5ss,3ss}_L40.tsv.gz}`
  may be used. `tool_maxentscan/local_maxent_models/` (`maxent.py` and its `.pyc`) is WEFT
  code and must not be opened; use the public archive `maxentscan_congenica.tar.gz`.
- **Other-model-class data:** `omicron_rbd_moulana2022` (SARS-CoV-2) follows the same rule
  as the other pathogen sets.
- **Not obtained:** WTCCC and other controlled-access human GWAS data (so the epistasis
  scanners' published benchmarks cannot be reproduced; GAMETES and the inbred panels are
  the public substitute); pneumococcal Maela alignment (manual Dryad download needed);
  MaxEntScan MEMset training sets; universal PBM data; PSICOV 150-protein benchmark;
  Thornton steroid-receptor tables; GPU3SNP; original BOOST / GBOOST; BEEML; InMoDe 1.1 jars.

## 10. Plant diversity panels (M20 — `validation/plants_k3.py`)

Two open-access inbred plant diversity panels under `/home/oliver/data/hgsse_pub_data/`
(read-only, no reformatting in place), used for the stratified three-way interaction scan
in [`validation/plants_k3.py`](../validation/plants_k3.py) with results in
[`validation/results/plants_k3.json`](../validation/results/plants_k3.json) and
[`validation/results/plants_k3.md`](../validation/results/plants_k3.md).

### 10.1 `arabidopsis_atwell2010`

- **Path (read-only):** `/home/oliver/data/hgsse_pub_data/arabidopsis_atwell2010/`
  (`call_method_75_TAIR9.csv`, `phenotype_published_raw.tsv`).
- **Dimensions & QC:** `M = 199` phenotyped accessions (all 199 match the genotype table),
  `L_raw = 214,051` SNPs across chromosomes 1–5; **0%** missing, **0%** heterozygotes,
  **0** multiallelic (>2-allele) sites on the 199 accessions. `MAF ≥ 0.05` leaves
  `L_qc = 204,599` SNPs; deterministic within-strata size-weighted LD pruning
  (`r² ≤ 0.2`, window 200 SNPs per chromosome) leaves `L_pruned = 37,680` SNPs
  (`chr1–5`: 9,663 / 4,660 / 8,313 / 6,906 / 8,138; thinned evenly for scanning to
  `L = 1,500` in Arm A / Arm B k=2 and `L = 1,000` in Arm B k=3).
- **Encoding quirks:** `phenotype_published_raw.tsv` is `latin-1` encoded.
- **Missing / heterozygote policy:** `missing="error"` (no missing or heterozygous calls).
- **Strata:** `hgsse.strata.strata_from_pcs(n_pcs=2, method='bins', n_bins=2, min_size=15, seed=0)`
  on 10,000 evenly spaced `MAF ≥ 0.05` SNPs → 4 balanced strata:
  `0|0` (`n=54`), `0|1` (`n=45`), `1|0` (`n=45`), `1|1` (`n=55`).
  Pairwise `k = 2` inflation on 1,000 pruned SNPs: `λ_q95 = 1.53 → 1.39` (unstratified → stratified).
- **Traits tested (all 4 binary):** `168_Chlorosis 16` (`n=176`, 92/84, `min_stratum=10`),
  `176_Leaf roll 10` (`n=177`, 78/99, `min_stratum=10`), `32_<i>avrPphB</i>` (`n=90`, 44/46,
  `min_stratum=5`), `35_<i>avrB</i>` (`n=87`, 32/55, 3/4 strata / 69 used, `min_stratum=5`).

### 10.2 `rice_44k_zhao2011`

- **Path (read-only):** `/home/oliver/data/hgsse_pub_data/rice_44k_zhao2011/`
  (`RiceDiversity.44K.germplasm.csv`, phenotype table, `Genotypes.csv.gz`, and PLINK
  `sativas413.{fam,map}` cross-check).
- **Dimensions & QC:** `M = 413` lines (`NSFTV.ID` matches 413/413 across germplasm,
  phenotypes, `Genotypes.csv.gz`, and PLINK `.fam`/`.map`), `L_raw = 36,901` SNPs across
  chromosomes 1–12; **0** multiallelic (>2-allele) sites, **4.34%** missing cells
  (`660,751`), **0.039%** heterozygotes (`6,009`). Requiring missing ≤ 0.05, het ≤ 0.05,
  and `MAF ≥ 0.05` leaves `L_qc = 25,060` SNPs; deterministic within-strata size-weighted
  LD pruning (`r² ≤ 0.2`, window 200 SNPs per chromosome, stratum-mean imputed for `r²`
  only) leaves `L_pruned = 1,321` SNPs (all 1,321 used in Arm A / Arm B k=2; thinned to
  `L = 1,000` in Arm B k=3).
- **Encoding quirks:** `RiceDiversity.44K.germplasm.csv` is `latin-1` encoded with a title
  row on line 0 (header on line 1). The PLINK zip archive contains `__MACOSX/` AppleDouble
  entries (ignored).
- **Missing / heterozygote policy:** heterozygotes coded as missing (`-1`). Arm A (CPU)
  uses `missing="complete_case"`; Arm B (GPU) uses `missing="major"` with a CPU
  `complete_case` re-score in G4.
- **Strata:** published `Sub-population` labels from `RiceDiversity.44K.germplasm.csv`:
  `ADMIX` (`n=62`), `AROMATIC` (`n=14`), `AUS` (`n=57`), `IND` (`n=87`), `TEJ` (`n=96`),
  `TRJ` (`n=97`). Pairwise `k = 2` inflation on all 1,321 pruned SNPs:
  `λ_q95 = 25.7 → 2.79` (unstratified → stratified).
- **Traits tested:** `Awn presence` (binary, `n=369`, 287/82, 4/6 strata / 286 used,
  `min_stratum=10`), `Leaf pubescence` (binary, `n=288`, 43/245, 2/6 strata / 109 used,
  `min_stratum=8`), `Blast resistance` (ordinal median split at 5.0, `n=385`, 197/188,
  5/6 strata / 372 used, `min_stratum=10`), `Flowering time at Arkansas` (continuous median
  split at 87.71, `n=374`, 187/187, 5/6 strata / 362 used, `min_stratum=10`).
- **Excluded binary traits (too sparse across strata):** `Seed color` (`0: 369, 1: 8`) and
  `Pericarp color` (`0: 343, 1: 34`).
