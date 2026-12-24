# Input formats

Small examples of every format are in [`examples/data/`](../examples/data/)
(simulated data, created by `examples/make_example_data.py`).

## VCF (all scripts)

* VCF 4.x, plain text (`.vcf`) or gzip-compressed (`.vcf.gz`), as read by
  scikit-allel.
* **FILTER.** Only records with FILTER `PASS` or `.` (no filter applied) are
  analysed. Records that failed a filter (any other value, e.g. `LowQual` or
  `q10;LowQual`, whether or not it is declared in a `##FILTER` header line)
  are dropped when the VCF is read, before the SNP filter below, with one
  warning that counts them by FILTER value. `--keep-filtered` (every script)
  keeps them. A VCF with no PASS or `.` record stops with an error.
* **SNPs only.** Records that are not SNPs (indels, MNPs and other multi-base
  variants, `*` and symbolic alleles such as `<DEL>`, and records without an
  ALT allele, `ALT = .`) are dropped when the VCF is read, with one warning
  that counts them. A VCF with no SNP record left stops with an error.
* **Biallelic sites only.** Every script stops if any SNP has more than one
  ALT allele (a multi-allelic indel is simply dropped). Filter first, e.g.
  `bcftools view -m2 -M2 -v snps`. Every script also stops if two SNP
  records share CHROM and POS: a multi-allelic site split into biallelic
  records (e.g. by `bcftools norm -m-`) would otherwise be counted as two
  sites, with the other ALT allele coded as REF or missing. Join split sites
  with `bcftools norm -m+` before the `bcftools view` filter above.
* Genotypes in the `GT` field. The scripts are written for **haploid** calls
  (`0`, `1`, `.`). Diploid calls are accepted by `diversity.py`,
  `structure.py`, `network.py` and `ld_decay.py` (alternate-allele counts
  0/1/2); `selection.py` uses only the first allele of each call (and logs
  how many calls were heterozygous); `recombination.py` refuses heterozygous
  calls.
* One ploidy per VCF. A VCF that mixes haploid calls (read as `0/.`) with
  diploid calls (`0/1`) is refused when the haploid calls are the majority
  (re-call the samples with one ploidy, or split the VCF); otherwise the
  haploid calls are treated as missing and counted in a warning.
* Missing calls (`.`) are allowed. Distances (`diversity.py`, `structure.py`,
  `network.py`) use the sites called in both samples of a pair; PCA replaces
  missing calls by the per-variant mean; `ld_decay.py` drops variants with
  more than 10% missing calls and uses the samples called at both variants;
  `selection.py` turns a missing call into N, which removes that codon;
  `recombination.py` writes it as N. Samples called at fewer than half of
  the sites are listed in a warning; `diversity.py`, `structure.py` and
  `network.py` stop if two samples share no called site (remove failed
  samples from the VCF).
* Records must be sorted by position within each contig (`bcftools sort`):
  `ld_decay.py` and `recombination.py` stop otherwise; `selection.py` sorts.
* Sample names must match the `strain` column of the metadata and, for
  `selection.py`, the tip names of the tree.
* For `selection.py`, `CHROM` and `POS` must refer to the same reference FASTA
  and GFF.

The whole VCF is loaded into memory; expect peak memory of the order of the
uncompressed VCF size (each script logs a warning when less is available).

## Metadata (`--meta`: `diversity.py`, `structure.py`, `network.py`)

Tab-separated text with a header line. A column named `strain` holds the
sample names; every other column is a categorical variable, and each one gets
its own coloured plot. Every value is read as text, so numeric sample names
(`101`, `007`) match the VCF exactly and a year stays `2019`. Spaces around
column names and strain names are ignored. A file with only the `strain`
column is valid (no coloured plots).

```
strain	habitat	location	lineage
S01	soil	North	A
S02	soil	South	A
```

The scripts stop if the file cannot be read, has no `strain` column, has an
empty or repeated strain name, or names none of the VCF samples. Samples
missing from the metadata, and empty values, trigger one warning and are
drawn in grey as "unknown" in every plot; metadata rows without a matching VCF
sample are ignored.

## Reference genome (`--fasta`: `selection.py`)

FASTA with one record per contig. Record IDs (the text after `>` up to the
first space) must match the VCF `CHROM` values and the GFF sequence IDs.
Lowercase (soft-masked) bases are accepted.

## Annotation (`--gff`: `selection.py`)

GFF3. CDS lines are grouped into coding sequences (transcripts) by their
`Parent` attribute (falling back to `gene`, then `ID`); a CDS with several
comma-separated Parents belongs to each of them. The phase column is
respected. NCBI RefSeq GFF3 files work as they are.

Multi-isoform files: when a transcript's own feature (`mRNA`, `transcript`,
...) has a `Parent` gene, only one transcript per gene is analysed, the one
with the longest total CDS length (ties: the alphabetically first transcript
ID), and the log reports how many alternative isoforms were dropped. Otherwise
the exons shared by alternative isoforms would be counted once per isoform in
the genome-wide sites and differences. A CDS whose Parent has no such feature
(no mRNA/gene hierarchy) is treated as a gene of its own. The `gene` column of
`PREFIX.tsv` holds the ID of the transcript used (without a leading `gene-`
or `cds-`).

## Tree (`--nwk`: `selection.py`)

Newick tree whose tip names are VCF sample names, for example the
`<prefix>.upgma.nwk` written by `structure.py` (which quotes names containing
spaces or any of `()[]':;,` in single quotes, as Newick requires). Tips without results are
labelled N/A; samples missing from the tree are still in the tables. Tip
names must be unique. The tree is drawn as given (its topology and branch
lengths); a tree without branch lengths is drawn as a cladogram, with a
warning.
