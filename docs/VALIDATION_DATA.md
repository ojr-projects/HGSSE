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
  (`--summary-only` rebuilds it without running anything).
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

### 3.3 Tree builder and phylogeny-aware simulator — used (`validation/msa_phylo.py`)
- `/home/oliver/micromamba/envs/phylo/bin/FastTreeMP` (FastTree 2.2.0, OpenMP)
- `/home/oliver/micromamba/envs/phylo/bin/iqtree3` (IQ-TREE 3.1.4, `--alisim`)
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

### 5.1 CH65, eqFP611, *Tetrahymena* — used (`validation/epistasis.py`)
- `ATLAS/ch65/CH65.csv` (2^16 genotypes; `MA90_log10Kd`, `SI06_log10Kd`, `G189E_log10Kd`) and
  `ATLAS/ch65/CH65_{MA90,SI06,G189E}_3order_biochem.txt` (published third-order terms).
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

## 6. What each open question should use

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
