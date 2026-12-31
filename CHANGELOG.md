# Changelog

## Unreleased

Results of the example data are unchanged.

* Input hardening: `selection.py` reads a reference FASTA that starts with a
  UTF-8 byte-order mark (before: its first contig was silently dropped) and
  exits if the first non-blank line does not start with `>`; every script
  exits with the file and line number on a truncated VCF data line (fewer
  than 8 fields; before: counted as a FILTER failure, or kept as an
  all-missing site with `--keep-filtered`) and on a non-positive or
  unparsable POS (before: silently read as 0).
* `ld_decay.py`: `--bin-size` larger than `--window` is rejected (before: an
  empty result with exit status 0).
* `--help` states the defaults of `network.py --distances`, `ld_decay.py
  --window`, `--bin-size` and `--subset`, and `recombination.py --jobs`.

* `structure.py` **(results change for unstructured samples)**: DAPC also
  scores k = 1 (one cluster at the global mean, the same Gaussian-mixture
  BIC with penalty (d + 1) log n) and chooses it when its BIC is at most that
  of every k = 2..10 k-means solution (before: k >= 2 always, so a single
  panmictic population was split into two artificial clusters). With k = 1
  the log reports "No population structure supported by BIC (k=1)", no LDA is
  run, `PREFIX.dapc.tsv` has `DAPC1` = NaN and `cluster` = 1 for every
  sample, and `PREFIX.dapc.clusters` is a figure with that note (no DAPC
  metadata figures). Structured data, including the example, give the same k
  as before.
* `ld_decay.py`: the half-decay distance has a block-bootstrap 95%
  confidence interval (200 replicates over genomic blocks, fixed seed),
  logged, shaded in the plot and written with the distance to the new
  `PREFIX.ld_decay.summary.tsv` (`half_decay_bp`, `half_decay_ci_low`,
  `half_decay_ci_high`, ...). `PREFIX.ld_decay.tsv` is unchanged.
* `network.py`: new opt-in `--scale-missing` scales each pair's differences
  by (sites / sites called in both samples) for collapsing and the tree, so
  samples with many missing calls are not pulled towards all others. Off by
  default; results without it are unchanged.

* `network.py` **(results change)**: samples are grouped by complete-linkage
  hierarchical clustering of their pairwise differences, cut at
  `--contract`, so every two members of a group differ at no more than
  `--contract` sites (before: greedily in VCF order against each group's
  first member, so the number and membership of groups depended on sample
  order and two members could differ at up to twice the threshold; with
  missing data, even `--contract 0` could group samples that differ). Ties
  are broken by natural sample-name order, which also numbers the groups
  (G1, G2, ...) and picks each group's representative (its first member),
  so results no longer depend on the sample order in the VCF.
* `selection.py` **(results change for GFF3 files with alternative
  isoforms)**: of several mRNA/transcript features with the same `Parent`
  gene, only the transcript with the longest total CDS (ties: first
  transcript ID) is analysed, and the log counts the isoforms dropped
  (before: every isoform was a separate gene, so shared exons were counted
  once per isoform in the genome-wide sites and differences; e.g. 293 extra
  transcripts of 258 genes in the NCBI RefSeq GFF3 of *Exophiala
  dermatitidis*). A CDS with several comma-separated Parents now belongs to
  each of them (before: to one transcript named by the whole list). GFF3
  files without an mRNA/gene hierarchy are read as before.

* All scripts **(results change for VCFs with failed FILTERs)**: records
  whose FILTER is neither `PASS` nor `.` (e.g. `LowQual`) are dropped when
  the VCF is read, with one warning that counts them by FILTER value
  (before: every record was analysed). `--keep-filtered` keeps them. The
  FILTER column is read directly, as scikit-allel reports `.` like a failed
  filter and sees only filters declared in `##FILTER` header lines.
* `structure.py` **(results change)**: DAPC tries k = 2..10 clusters (before:
  3..10, so two populations could never be found) and scores each k-means
  solution by the BIC of a Gaussian mixture with the k-means centroids, one
  shared variance and the cluster fractions as weights, with penalty
  (k d + k) log n for d retained PCs (before: n log(RSS/n) + k log n). The
  old score ranks k exactly like the hard-assignment Gaussian likelihood,
  which rewards every split: on simulated data two populations gave k = 3..9
  and three gave k = 3..6. The new score found 2, 3, 4 and 5 simulated
  populations exactly (F_ST >= 0.2; with weak structure, F_ST = 0.05, it
  can underestimate k). With k = 2 there is one discriminant axis:
  `PREFIX.dapc.tsv` has only `DAPC1`, and the DAPC figures are strip plots
  (with per-group densities in the `.annotated` figures) instead of scatter
  plots.
* `ld_decay.py` **(results change)**: `--min-samples` counts the carriers of
  the minor allele, min(samples with ALT, samples with REF) among the
  called samples (before: only ALT carriers, so a REF singleton such as 9
  ALT / 1 REF passed `--min-samples 2`). An unsorted VCF now stops even if
  none of its variants passes the filters.

* All scripts **(results change for VCFs with non-SNP records)**: records
  that are not SNPs (indels, MNPs, `*` and symbolic alleles, and records with
  `ALT = .`) are dropped when the VCF is read, with one warning that counts
  them, before the check for multi-allelic sites (before: every script but
  `selection.py` analysed them as if they were SNPs, and a multi-allelic
  indel stopped the run). A
  multi-allelic SNP still stops the run. A VCF with no SNP record left stops
  with a clear error (before: "pairs of samples share no called site").
* All scripts **(stop on input that ran before)**: a VCF with two SNP
  records at the same CHROM and POS stops with an error naming the
  positions. A multi-allelic site split into biallelic records (e.g. by
  `bcftools norm -m-`) passed the multi-allelic check record by record and
  was analysed as several sites, with the other ALT allele coded as REF (or
  missing). For example, two samples carrying different ALT alleles at a
  site differed at two "sites" instead of one, which inflated pairwise
  divergence and differences (diversity, structure tree and PCA, network).
  It also added zero-distance pairs to the first LD bin, and in selection a
  split record filled with missing calls (`bcftools norm --multi-overlaps .`)
  could turn a carrier's codon into N, which removed it from the comparison. An indel at the position of a SNP is not a duplicate,
  because it is dropped first.
* `ld_decay.py`: pairwise r² are computed in blocks as BLAS matrix products,
  7.8–22× faster, with bit-identical r² and bins. Tip: on a shared machine,
  `OPENBLAS_NUM_THREADS=4` limits the BLAS threads, often at no loss of
  speed.
* `selection.py`: each sample's dN/dS counts come from the reference's
  per-gene totals and only the codons in which the sample differs, 12–50×
  faster, with bit-identical results. `EXACT_COUNTS = True` in
  `popgen/analyses/selection.py` accumulates the counts exactly in integers
  instead (values change only in the last digits, about 1e-14).

## 1.11 (2026-11-27)

Input checks and edge cases found in an audit of 1.10. Results of the
example data and of valid inputs are unchanged.

* All scripts: a VCF with duplicate sample names, or metadata with two
  columns that have the same name after surrounding spaces are removed, is
  refused (before: the duplicates were silently summed in the selection
  summary, or the run crashed later).
* All scripts: `--out` must be a prefix `DIR/NAME`; `.`, `..`, an empty
  value or a trailing `/` are refused (before: `--out .` wrote into the
  parent directory).
* `recombination.py`: a contig whose name is only dots (`.`, `..`) gets the
  file name `_` (before: its work directory resolved to the results
  directory, which was then deleted).
* `selection.py` **(results change for inconsistent input)**: a gene with a
  CDS outside its FASTA contig, or with CDS on more than one contig or
  strand, is skipped with a warning (before: a truncated or shifted coding
  sequence was analysed). VCF records at position 0 are ignored.
* `ld_decay.py`: positions are 64-bit, so a window that reaches past
  2^31 bp no longer silently finds no pairs.
* `structure.py`: when LDA fails on degenerate (for example clonal) clusters,
  DAPC is skipped with a warning instead of stopping the run; ellipses of
  collinear groups are drawn as lines instead of NaN.
* `network.py`: `--meta` is checked before any output is written.
* `diversity.py`: a VCF with fewer than 2 samples stops with a clear error
  before any output.

## 1.10 (2026-11-19)

Results of earlier versions differ where marked **(results change)**; re-run
analyses whose results you report.

Methods and results:

* `selection.py` **(results change)**: codon pairs that involve a stop codon
  are no longer counted (no sites, no differences; before, they counted half
  their sites). dN/dS is `inf` when dS = 0 < dN (before: NaN), for genes and
  genome-wide alike.
* `selection.py` **(results change)**: per-gene rows are in GFF order on
  every run (before, the order was random for more than 20 genes).
* `selection.py`: the tree figures draw the supplied tree as given (its
  topology and branch lengths; before, tips were re-clustered by UPGMA,
  which changed the topology of trees that are not ultrametric). The files
  are named `PREFIX.dN.tree.*`, `PREFIX.dS.tree.*` and `PREFIX.dN_dS.tree.*`
  (before: `.upgma.`).
* `ld_decay.py` **(results change)**: the half-decay distance is where the
  smoothed curve falls to half of its own maximum (before: half of the
  largest raw bin mean, so one sparse bin could give an extrapolated
  distance). No distance is reported when the curve's peak is not above
  half. The LD table gains an `n_pairs` column.
* `diversity.py` **(figures change)**: heatmap dendrograms are average-linkage
  (UPGMA) trees of the distance matrix (before: seaborn clustered the matrix
  rows as Euclidean vectors), with a legend for the metadata colour bar.
* `structure.py`: the UPGMA Newick quotes sample names containing spaces or
  `()[]':;,`, and keeps 10 significant digits in branch lengths (before:
  6 decimals, which rounded very short branches to zero). The tree is written
  before PCA and DAPC; when DAPC is impossible it is skipped with a warning
  instead of stopping the run.
* `recombination.py`: a failed Phi run (for example killed for lack of
  memory) is logged, counted in the summary ("Phi runs failed") and gives
  exit status 2 after all outputs are written; when no contig gives a PHI
  p-value the summary says "not tested" (before: "not rejected"). A
  non-finite p-value printed by Phi is treated as missing (before, it set
  every larger Holm-adjusted p-value to 1). For PHI by permutation,
  `phi_mean` and `phi_z` are the permutation values (before: NA).
* `recombination.py --resume` reuses a Phi log only for the same alignment
  (each log starts with a checksum of the contig's genotypes) and, for a
  permutation test, only with at least as many permutations; logs of 1.01
  are not reused. Contigs whose names map to the same file name get
  separate logs.
* Figures **(figures change)**: a metadata category has the same colour in
  every figure of `diversity.py`, `structure.py` and `network.py`; samples
  without a value are grey "unknown" (before: dropped or white).
* `network.py`: `--diameter` default 0.05 (before: 0.001, too small to see).

Input checks:

* Metadata values are read as text, so numeric sample names (`101`, `007`)
  match the VCF. The scripts stop on an empty or repeated strain name or
  when no VCF sample is in the metadata.
* A VCF that mixes haploid and diploid calls is refused when the haploid
  calls are the majority, else they are counted as missing with a warning
  (before, every haploid call was silently treated as missing).
* `ld_decay.py` and `recombination.py` stop on records not sorted by
  position; `selection.py` sorts them.
* `diversity.py`, `structure.py` and `network.py` warn about samples called
  at fewer than half of the sites and stop if two samples share no called
  site.
* `selection.py` stops with a clear message when no SNP matches the FASTA or
  no gene lies in the VCF region, and on duplicate tip names in the tree.
* Numeric options are checked (for example `--jobs 0` used to hang).

Other changes:

* `generate_citations.py` prints its report; `--out FILE` writes it to a
  file (before: always overwrote `results/citations.txt` in the current
  directory).
* `selection.py --jobs N` sets the number of worker processes.
* Logs record the PopGen version, the command, the working directory, all
  warnings and any error; tables are written under a temporary name and
  renamed when complete.
* `tools/install_phipack.py` does not replace a `Phi` it did not build
  unless given `--force`, and tries the next download URL after an
  interrupted download.
* The code is a Python package (`popgen/`); the `scripts/` commands are
  unchanged, and `pip install -e . --no-deps` optionally adds `popgen-*`
  commands.

## 1.01 (2026-10-22)

* `requirements.txt` pins pyparsing 3.2.3; newer versions emit deprecation
  warnings through matplotlib 3.10.3 and may later stop working with it.
* `tools/install_phipack.py` downloads PhiPack from the bioconda mirror first
  and from the authors' site only if that fails (the authors' site refuses
  many automated downloads).

## 1.00 (2026-10-22)

First public release.

* Analyses: pairwise divergence (`diversity.py`), PCA, DAPC and UPGMA tree
  (`structure.py`), genotype minimum spanning tree (`network.py`), LD decay
  (`ld_decay.py`), Nei–Gojobori dN/dS against the reference (`selection.py`),
  PhiPack recombination tests (`recombination.py`) and a software version
  report (`generate_citations.py`).
* Installation into a local Python virtual environment with pinned package
  versions; `tools/install_phipack.py` builds PhiPack from verified source.
* Simulated example dataset and a pytest suite, including end-to-end runs of
  every script on the example data.
