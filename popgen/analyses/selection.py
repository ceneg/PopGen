"""
dN/dS of every sample against the reference (Nei-Gojobori 1986, Jukes-Cantor
corrected), per gene and pooled genome-wide, with the genome-wide values drawn
on a tree.
"""

import argparse
import logging
import math
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo, SeqIO
from Bio.Seq import Seq

from popgen.dnds import (
    dnds_ratio,
    jukes_cantor,
    pairwise_counts_from_changes,
    reference_totals,
)
from popgen.cli import add_keep_filtered_argument, add_out_argument, positive_int
from popgen.genotypes import contig_rows, haploid_alleles
from popgen.io import ensure_output_dirs, read_vcf, safe_name, write_table
from popgen.plotting import save_figure
from popgen.runlog import die, setup_logging

log = logging.getLogger("selection")

# Genes per task of the worker pool
GENE_CHUNK = 20
# Columns of the per-gene table
RESULT_COLUMNS = ["gene", "strain", "dN", "dS", "dN/dS", "pN", "pS",
                  "N_diff", "S_diff", "N_sites", "S_sites"]
# Failed genes listed one by one in the log
MAX_LISTED_FAILURES = 20
# Exact integer accumulation of dN/dS counts (see process_gene)
EXACT_COUNTS = False


def first_names(names, n: int = 3) -> str:
    """The first ``n`` names, comma-separated, with "..." if there are more."""
    names = [str(x) for x in names]
    return ", ".join(names[:n]) + (", ..." if len(names) > n else "")


def report_failures(errors: list[str], n_genes: int) -> None:
    """Log every failed gene (at most ``MAX_LISTED_FAILURES``); exit if all failed."""
    if not errors:
        return
    log.warning(f"Warning: {len(errors)} of {n_genes} genes failed and were skipped:")
    for err in errors[:MAX_LISTED_FAILURES]:
        log.warning(f"  {err}")
    if len(errors) > MAX_LISTED_FAILURES:
        log.warning(f"  and {len(errors) - MAX_LISTED_FAILURES} more")
    if len(errors) == n_genes:
        die("every gene failed; see the messages above.")


def count_partial_codons(genes: dict) -> int:
    """Genes whose CDS length after the phase trim is not a multiple of 3."""
    n = 0
    for cds_list in genes.values():
        minus = cds_list[0]["strand"] == "-"
        phase = cds_list[-1]["phase"] if minus else cds_list[0]["phase"]
        n += (sum(c["end"] - c["start"] for c in cds_list) - phase) % 3 != 0
    return n


def load_reference_genome(fasta_path: str) -> dict[str, str]:
    """
    Load the reference as {contig: uppercase sequence string}. Uppercasing
    removes soft-masking, whose lowercase codons are not in the codon table.
    """
    log.info(f"Loading reference genome from: {fasta_path}")
    # utf-8-sig: a UTF-8 byte-order mark would hide the first '>' header, and
    # Biopython would skip the whole first contig as a leading comment
    try:
        with open(fasta_path, encoding="utf-8-sig") as fh:
            first = next((line for line in fh if line.strip()), "")
        if first and not first.lstrip().startswith(">"):
            die(f"{fasta_path} is not a FASTA file: its first non-blank line "
                f"does not start with '>' ({first.strip()[:40]!r}).")
        with open(fasta_path, encoding="utf-8-sig") as fh:
            ref_genome = {
                rec.id: str(rec.seq).upper() for rec in SeqIO.parse(fh, "fasta")
            }
    except Exception as e:
        die(f"could not load the reference genome: {e}")
    if not ref_genome:
        die(f"no sequences found in {fasta_path}")
    log.info(f"Loaded {len(ref_genome)} contigs.")
    return ref_genome


def strip_id_prefix(feature_id: str) -> str:
    """GFF ID without a leading ``gene-`` or ``cds-`` (NCBI style)."""
    if feature_id.startswith("gene-"):
        feature_id = feature_id[5:]
    if feature_id.startswith("cds-"):
        feature_id = feature_id[4:]
    return feature_id


def canonical_isoforms(
    transcripts: dict[str, list[dict]], gene_of: dict[str, str]
) -> tuple[dict[str, list[dict]], int, int]:
    """
    Keep one transcript per gene: the one with the longest total CDS length,
    ties broken by the smaller transcript ID.

    Without this, the exons that alternative isoforms share would be counted
    once per isoform in the genome-wide pooled sites and differences.

    Args:
        transcripts: {transcript_id: CDS list}, in GFF order.
        gene_of: {transcript_id: gene_id} for transcripts whose GFF feature
            names a Parent gene; other transcripts are genes of their own.

    Returns:
        tuple: ({transcript_id: CDS list} of the kept transcripts in GFF
        order, number of transcripts dropped, number of genes with more than
        one transcript).
    """
    by_gene = defaultdict(list)
    for tid in transcripts:
        by_gene[gene_of.get(tid, tid)].append(tid)

    def cds_length(tid):
        return sum(c["end"] - c["start"] for c in transcripts[tid])

    keep = set()
    n_multi = 0
    for tids in by_gene.values():
        if len(tids) > 1:
            n_multi += 1
        keep.add(min(tids, key=lambda t: (-cds_length(t), t)))
    kept = {tid: cds for tid, cds in transcripts.items() if tid in keep}
    return kept, len(transcripts) - len(kept), n_multi


def parse_gff(gff_path: str) -> dict[str, list[dict]]:
    """
    Collect CDS features per gene from a GFF3 file, one transcript per gene.

    CDS lines are grouped into transcripts by their ``Parent`` attribute (else
    ``gene``, else ``ID``); a CDS with several comma-separated Parents belongs
    to each of them. A transcript whose own feature (mRNA, transcript, ...)
    has a ``Parent`` belongs to that gene, and of several transcripts of one
    gene only the one with the longest total CDS is kept (``canonical_isoforms``).
    A CDS Parent without such a feature (no mRNA/gene hierarchy) is a gene of
    its own.

    Returns:
        dict: {transcript_id: [{"chrom", "start", "end", "strand", "phase"}]}
        in GFF order, IDs without a leading ``gene-`` or ``cds-``, with 0-based
        half-open coordinates, sorted by start.
    """
    log.info(f"Parsing GFF file: {gff_path}")
    transcripts = defaultdict(list)
    parent_of = {}  # feature ID -> its Parent, for non-CDS features
    try:
        with open(gff_path) as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 9:
                    continue

                chrom, _, feature, start, end, _, strand, phase, attr = parts

                attr_dict = {}
                for item in attr.split(";"):
                    if "=" in item:
                        key, val = item.strip().split("=", 1)
                        attr_dict[key] = val

                if feature != "CDS":
                    if "ID" in attr_dict and attr_dict.get("Parent"):
                        parent_of.setdefault(attr_dict["ID"], attr_dict["Parent"])
                    continue

                parents = attr_dict.get("Parent")
                if parents:
                    tids = [p for p in parents.split(",") if p]
                else:
                    tid = attr_dict.get("gene") or attr_dict.get("ID")
                    tids = [tid] if tid else []

                for tid in tids:
                    transcripts[tid].append(
                        {
                            "chrom": chrom,
                            "start": int(start) - 1,  # 0-based
                            "end": int(end),  # 0-based exclusive (GFF is 1-inclusive)
                            "strand": strand,
                            "phase": int(phase) if phase in ("0", "1", "2") else 0,
                        }
                    )

        kept, n_dropped, n_multi = canonical_isoforms(transcripts, parent_of)
        if n_dropped:
            log.info(
                f"Alternative isoforms: kept the longest-CDS transcript of each "
                f"gene with several (genes: {n_multi}); dropped transcripts: "
                f"{n_dropped}, so that shared exons are counted once."
            )

        genes = {}
        for tid, cds_list in kept.items():
            genes.setdefault(strip_id_prefix(tid), []).extend(cds_list)
        for cds_list in genes.values():
            cds_list.sort(key=lambda x: x["start"])

        log.info(f"Found {len(genes)} genes with CDS entries.")
        return genes

    except Exception as e:
        die(f"could not parse the GFF: {e}")


def reconstruct_genomes_from_vcf(vcf_path: str, ref_genome: dict[str, str],
                                 keep_filtered: bool = False) -> tuple:
    """
    Collect the SNPs needed to reconstruct each sample's coding sequences.

    Only single-base REF/ALT variants are used (indels would shift the
    reading frame), and only those whose REF matches the reference FASTA.
    Uses the first allele of each call (haploid data, or homozygous diploid;
    heterozygous calls are counted in a warning).

    Returns: (variants_by_chrom, samples), where variants_by_chrom is
    {chrom: {"pos": 0-based sorted positions, "gt": (n, n_samples) allele
    indices (-1 = missing), "alleles": (n, n_alleles) REF + ALT bases}}.
    """
    log.info("Reconstructing genomes from VCF...")
    samples, gt, callset = read_vcf(
        vcf_path,
        fields=[
            "samples",
            "calldata/GT",
            "variants/POS",
            "variants/CHROM",
            "variants/ALT",
            "variants/REF",
        ],
        keep_filtered=keep_filtered,
    )

    gt_hap = haploid_alleles(gt, "first")  # Haploid, or first allele (warned)

    chroms = callset["variants/CHROM"]
    poss = callset["variants/POS"] - 1
    refs = callset["variants/REF"].astype(str)
    alts = callset["variants/ALT"].astype(str)
    if alts.ndim == 1:
        alts = alts[:, None]
    alleles = np.char.upper(np.column_stack([refs, alts]))

    # SNP: one-base REF and every non-empty ALT one base
    lens = np.char.str_len(alleles)
    is_snp = (lens[:, 0] == 1) & np.all((lens[:, 1:] == 1) | (lens[:, 1:] == 0), axis=1)
    if (~is_snp).any():
        log.info(f"Skipping {int((~is_snp).sum())} non-SNP variants (indels / MNPs).")

    variants_by_chrom = {}
    n_ref_mismatch = 0
    n_off_contig = 0
    rows_by_contig = contig_rows(chroms, poss, "sort")
    for chrom, idx in rows_by_contig.items():  # VCF order
        idx = idx[is_snp[idx]]  # sorted by position
        if chrom not in ref_genome:
            n_off_contig += len(idx)
            continue
        seq = ref_genome[chrom]
        in_range = (poss[idx] >= 0) & (poss[idx] < len(seq))
        n_off_contig += int((~in_range).sum())
        idx = idx[in_range]
        ref_base = np.array([seq[p] for p in poss[idx]], dtype="U1")
        matches = ref_base == alleles[idx, 0]
        n_ref_mismatch += int((~matches).sum())
        idx = idx[matches]
        if len(idx):
            variants_by_chrom[chrom] = {
                "pos": poss[idx],
                "gt": gt_hap[idx],
                "alleles": alleles[idx],
            }

    if n_off_contig:
        log.warning(f"Warning: skipped {n_off_contig} SNPs outside the FASTA "
                    "contigs.")
    if n_ref_mismatch:
        log.warning(f"Warning: skipped {n_ref_mismatch} SNPs whose REF mismatches "
                    "the FASTA.")
    if not variants_by_chrom:
        die("no SNP of the VCF could be placed on the reference: check that the "
            f"VCF contigs ({first_names(rows_by_contig)}) match the FASTA record "
            f"ids ({first_names(ref_genome)}) and that REF matches the FASTA.")

    return variants_by_chrom, samples


# Data shared by the worker processes (set by init_worker)
worker_ref_genome = None
worker_variants = None
worker_samples = None


def init_worker(ref_genome, variants_by_chrom, samples) -> None:
    """Set the data shared by all workers (module globals)."""
    global worker_ref_genome, worker_variants, worker_samples
    worker_ref_genome = ref_genome
    worker_variants = variants_by_chrom
    worker_samples = samples


def gene_snps(ref_seq: str, cds_list: list[dict], variants: dict | None) -> tuple:
    """
    Concatenated reference CDS of one gene and the SNPs inside it.

    Args:
        ref_seq: Uppercase contig sequence.
        cds_list: CDS dicts of the gene, sorted by start.
        variants: The contig's entry from ``reconstruct_genomes_from_vcf`` or None.

    Returns:
        tuple: (full_ref, cds_pos, gt, alleles): the CDS concatenated in
        genomic order (no phase trim, not reverse-complemented); each SNP's
        position in full_ref; its (n_hits, n_samples) allele indices; its
        (n_hits, n_alleles) REF + ALT bases. The last three are None without
        SNPs.
    """
    if len({(c["chrom"], c["strand"]) for c in cds_list}) > 1:
        raise ValueError("CDS features on more than one contig or strand")
    for c in cds_list:
        if not 0 <= c["start"] < c["end"] <= len(ref_seq):
            raise ValueError(f"CDS {c['start'] + 1}..{c['end']} outside contig "
                             f"{c['chrom']} (length {len(ref_seq)})")
    full_ref = "".join(ref_seq[c["start"] : c["end"]] for c in cds_list)
    if variants is None:
        return full_ref, None, None, None

    v_pos = variants["pos"]
    s_idx = np.searchsorted(v_pos, cds_list[0]["start"])
    e_idx = np.searchsorted(v_pos, max(c["end"] for c in cds_list))
    if s_idx >= e_idx:
        return full_ref, None, None, None
    # Map genomic positions of SNPs inside a CDS to positions in full_ref (a
    # SNP in two overlapping CDS, e.g. at a programmed frameshift, is in both)
    rel = np.arange(s_idx, e_idx)
    offset = 0
    hits, cds_pos = [], []
    for cds in cds_list:
        start, end = cds["start"], cds["end"]
        inside = rel[(v_pos[rel] >= start) & (v_pos[rel] < end)]
        hits.append(inside)
        cds_pos.append(v_pos[inside] - start + offset)
        offset += end - start
    hits = np.concatenate(hits)
    if not len(hits):
        return full_ref, None, None, None
    return (full_ref, np.concatenate(cds_pos), variants["gt"][hits],
            variants["alleles"][hits])


def cds_orientation(cds_list: list[dict]) -> tuple[bool, int]:
    """(minus strand?, phase of the 5' CDS) of one gene."""
    minus = cds_list[0]["strand"] == "-"
    return minus, cds_list[-1]["phase"] if minus else cds_list[0]["phase"]


def trim_and_orient(x: str, minus: bool, phase: int) -> str:
    """Drop the leading partial codon (5' phase), then orient 5'->3'."""
    if minus:
        return str(Seq(x[: len(x) - phase]).reverse_complement())
    return x[phase:]


def called_base(gi, alleles, k: int) -> str:
    """Base of SNP ``k`` for allele index ``gi[k]``; N if missing or unknown."""
    a = gi[k]
    if a < 0 or a >= alleles.shape[1] or not alleles[k, a]:
        return "N"
    return alleles[k, a]


def build_gene_sequences(
    ref_seq: str, cds_list: list[dict], variants: dict | None, n_samples: int
) -> tuple[str, list[str]]:
    """
    Build the reference and per-sample coding sequences of one gene, in
    5'->3' orientation and starting at the first complete codon (GFF phase).

    ``process_gene`` uses ``gene_codon_changes`` instead, which yields only the
    codons that differ.

    Args:
        ref_seq: Uppercase contig sequence.
        cds_list: CDS dicts of the gene, sorted by start.
        variants: The contig's entry from ``reconstruct_genomes_from_vcf`` or None.
        n_samples: Number of samples.

    Returns:
        tuple: (reference CDS string, list of sample CDS strings). Missing
        calls become N, which removes that codon from the comparison.
    """
    full_ref, cds_pos, g, alleles = gene_snps(ref_seq, cds_list, variants)
    sample_seqs = [full_ref] * n_samples
    if cds_pos is not None:
        for samp_idx in range(n_samples):
            gi = g[:, samp_idx]
            changed = gi != 0
            if not changed.any():
                continue
            seq_list = list(full_ref)
            for k in np.flatnonzero(changed):
                seq_list[cds_pos[k]] = called_base(gi, alleles, k)
            sample_seqs[samp_idx] = "".join(seq_list)

    minus, phase = cds_orientation(cds_list)
    ref_out = trim_and_orient(full_ref, minus, phase)
    return ref_out, [ref_out if x is full_ref else trim_and_orient(x, minus, phase)
                     for x in sample_seqs]


COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def gene_codon_changes(
    ref_seq: str, cds_list: list[dict], variants: dict | None, n_samples: int
) -> tuple[str, list[tuple]]:
    """
    The reference coding sequence of one gene (as ``build_gene_sequences``)
    and, per sample, only the codons that differ from it.

    SNP positions are mapped once per gene to (codon index, position in the
    codon) of the trimmed, 5'->3' sequence; SNPs in the dropped leading
    partial codon or the trailing partial codon are discarded.

    Returns:
        tuple: (reference CDS string, list with one tuple per sample of
        sorted (codon index, sample codon) pairs). Missing calls put N in
        their codon. Equal tuples mean equal sample sequences.
    """
    full_ref, cds_pos, g, alleles = gene_snps(ref_seq, cds_list, variants)
    minus, phase = cds_orientation(cds_list)
    ref_out = trim_and_orient(full_ref, minus, phase)
    no_change = ()
    if cds_pos is None:
        return ref_out, [no_change] * n_samples

    # Position in the trimmed, oriented sequence
    if minus:
        t = (len(full_ref) - phase - 1) - cds_pos
    else:
        t = cds_pos - phase
    n_codons = len(ref_out) // 3
    keep = (t >= 0) & (t < 3 * n_codons)
    if not keep.any():
        return ref_out, [no_change] * n_samples
    t = t[keep]
    g = g[keep]
    alleles = np.char.upper(alleles[keep])
    codon_idx = (t // 3).tolist()
    within = (t % 3).tolist()

    changes = []
    for samp_idx in range(n_samples):
        gi = g[:, samp_idx]
        ks = np.flatnonzero(gi != 0)
        if not len(ks):
            changes.append(no_change)
            continue
        codons = {}
        for k in ks.tolist():
            base = called_base(gi, alleles, k)
            if minus:
                base = base.translate(COMPLEMENT)
            ci = codon_idx[k]
            codon = codons.get(ci)
            if codon is None:
                codon = list(ref_out[3 * ci : 3 * ci + 3])
                codons[ci] = codon
            codon[within[k]] = base
        changes.append(tuple(sorted((ci, "".join(c)) for ci, c in codons.items())))
    return ref_out, changes


def process_gene(item: tuple[str, list[dict]]) -> tuple[list[dict], str | None]:
    """
    Nei-Gojobori counts of one gene for every sample (run in a worker).

    Args:
        item: (gene_id, CDS list).

    Returns:
        tuple: (one result dict per sample, error message or None).
    """
    gene_id, cds_list = item

    chrom = cds_list[0]["chrom"]
    if chrom not in worker_ref_genome:
        return [], None

    try:
        r_seq, s_changes = gene_codon_changes(
            worker_ref_genome[chrom],
            cds_list,
            worker_variants.get(chrom),
            len(worker_samples),
        )
        ref = reference_totals(r_seq)
        results = []
        cache = {}  # keyed on the tuple of changed codons
        for sample, changes in zip(worker_samples, s_changes):
            if changes not in cache:
                # exact=False keeps the float summation order of
                # calculate_pairwise_dnds, so outputs (and tests/golden) are
                # bit-for-bit unchanged; exact=True moves last digits (~1e-14).
                cache[changes] = pairwise_counts_from_changes(
                    ref.codons, ref, dict(changes), exact=EXACT_COUNTS)
            pN, pS, n_diff, s_diff, n_sites, s_sites = cache[changes]
            dN, dS = jukes_cantor(pN), jukes_cantor(pS)
            results.append(
                {
                    "gene": gene_id,
                    "strain": sample,
                    "dN": dN,
                    "dS": dS,
                    "dN/dS": dnds_ratio(dN, dS),
                    "pN": pN,
                    "pS": pS,
                    "N_diff": n_diff,
                    "S_diff": s_diff,
                    "N_sites": n_sites,
                    "S_sites": s_sites,
                }
            )
        return results, None
    except Exception as e:
        return [], f"{gene_id}: {e}"


def default_jobs() -> int:
    """CPUs available to this process (CPU affinity where known), minus one."""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        n = os.cpu_count() or 1
    return max(1, n - 1)


def run_genes(
    ref_genome, variants_by_chrom, samples, genes: dict, jobs: int
) -> tuple[pd.DataFrame, list[str]]:
    """
    Count every gene in ``jobs`` worker processes.

    With the fork start method the workers inherit the (read-only) data
    copy-on-write instead of each receiving a pickled copy (ADR-4); other start
    methods pass it to ``init_worker``.

    Returns:
        tuple: (DataFrame with one row per gene and sample, in gene order and
        then sample order; error messages of the genes that failed).
    """
    log.info(f"Calculating dN/dS using {jobs} parallel processes...")
    items = list(genes.items())

    init_worker(ref_genome, variants_by_chrom, samples)
    if "fork" in mp.get_all_start_methods():
        executor = ProcessPoolExecutor(max_workers=jobs,
                                       mp_context=mp.get_context("fork"))
    else:
        executor = ProcessPoolExecutor(
            max_workers=jobs,
            initializer=init_worker,
            initargs=(ref_genome, variants_by_chrom, samples),
        )

    all_results, errors = [], []
    try:
        with executor:
            results = executor.map(process_gene, items, chunksize=GENE_CHUNK)
            for count, (res, err) in enumerate(results, 1):
                all_results.extend(res)
                if err:
                    errors.append(err)
                if count % 500 == 0:
                    log.info(f"Processed {count}/{len(items)} genes...")
    except BrokenProcessPool:
        die("a worker process died (out of memory?); try a smaller --jobs.")

    log.info(f"Finished processing {len(items)} genes.")
    return pd.DataFrame(all_results, columns=RESULT_COLUMNS), errors


def genes_in_vcf_region(genes: dict, variants_by_chrom: dict) -> dict:
    """
    Keep genes that overlap the region spanned by the VCF's SNPs (first to last
    SNP of each contig). Genes outside it have no genotype information, so
    counting their sites as invariant would deflate genome-wide dN and dS
    (e.g. for a VCF restricted to one region).

    Args:
        genes: {gene_id: CDS list} from ``parse_gff``.
        variants_by_chrom: From ``reconstruct_genomes_from_vcf``.

    Returns:
        dict: The retained genes.
    """
    spans = {c: (v["pos"][0], v["pos"][-1]) for c, v in variants_by_chrom.items()}
    kept = {}
    for gene_id, cds_list in genes.items():
        span = spans.get(cds_list[0]["chrom"])
        if span is None:
            continue
        start = min(c["start"] for c in cds_list)
        end = max(c["end"] for c in cds_list)
        if start <= span[1] and end > span[0]:
            kept[gene_id] = cds_list
    return kept


def summarise_by_strain(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Genome-wide dN, dS per strain, pooled over all genes: total differences
    divided by total sites (pN, pS), then Jukes-Cantor corrected. Genes
    without differences count as sites.
    """
    count_cols = ["N_diff", "S_diff", "N_sites", "S_sites"]
    sums = results_df.groupby("strain")[count_cols].sum()
    strain_df = pd.DataFrame(index=sums.index)
    p_n = sums["N_diff"] / sums["N_sites"]
    p_s = sums["S_diff"] / sums["S_sites"]
    strain_df["dN"] = jukes_cantor(p_n.to_numpy())
    strain_df["dS"] = jukes_cantor(p_s.to_numpy())
    strain_df["dN/dS"] = dnds_ratio(strain_df["dN"], strain_df["dS"])
    strain_df["pN"] = p_n
    strain_df["pS"] = p_s
    strain_df = pd.concat([strain_df, sums], axis=1)
    strain_df["genes"] = results_df.groupby("strain").size()
    return strain_df


def format_value(val) -> str:
    """Format a tree label value: two significant digits below 10, else one decimal."""
    if not isinstance(val, (int, float)):
        return str(val)
    if np.isinf(val):
        return "inf"
    if np.isnan(val):
        return "nan"
    if val == 0:
        return "0.00"
    if abs(val) < 1e-5:
        return "< 1e-5"
    if abs(val) < 10:
        decimals = max(0, 1 - math.floor(math.log10(abs(val))))
        return f"{val:.{decimals}f}"
    return f"{val:.1f}"


def draw_annotated_tree(tree, values: dict, metric: str, title: str, paths) -> None:
    """
    Draw the tree as given (topology and branch lengths of the Newick file)
    with each tip labelled "<name> (<metric>: <value>)", N/A for tips without
    results. Writes PREFIX.<metric>.tree.png/svg.

    Args:
        tree: Bio.Phylo tree (not modified).
        values: Strain name -> metric value.
        metric: Column name, used in the labels and (via safe_name) file names.
        title: Figure title suffix.
        paths: Output paths from ``ensure_output_dirs``.
    """
    def label(clade):
        if not clade.is_terminal():
            return None
        value = format_value(values[clade.name]) if clade.name in values else "N/A"
        return f"{clade.name} ({metric}: {value})"

    n_tips = tree.count_terminals()
    fig, ax = plt.subplots(figsize=(20, max(8, 0.25 * n_tips)))
    Phylo.draw(tree, axes=ax, do_show=False, label_func=label)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_yticks([])
    ax.set_ylabel("")
    ax.set_title(f"Phylogenetic Tree Annotated with {title}", fontsize=16)
    fig.tight_layout()

    stem = f"{safe_name(metric)}.tree"
    save_figure(fig, paths, stem, bbox_inches="tight", png_kwargs={"dpi": 300})
    log.info(f"Saved {metric} tree to {paths.png(stem)}")


def validate_tree(nwk: str, vcf: str):
    """
    Read the Newick tree and check that it shares samples with the VCF (only
    the VCF header is read). Exits on error or duplicate tip names; warns
    about partial overlap and a tree without branch lengths.

    Returns:
        The Bio.Phylo tree.
    """
    log.info(f"Validating tree file: {nwk}...")
    if not Path(nwk).exists():
        die(f"Tree file '{nwk}' does not exist.")

    try:
        tree = Phylo.read(nwk, "newick")
    except Exception as e:
        die(f"Invalid tree file: {e}")
    tip_names = [term.name for term in tree.get_terminals()]
    tree_samples = set(tip_names)

    if not tree_samples:
        die("Tree contains no terminal nodes (samples).")
    if len(tree_samples) < len(tip_names):
        dup = sorted({n for n in tip_names if tip_names.count(n) > 1}, key=str)
        die(f"Tree has duplicate tip names: {first_names(dup)}.")
    if not any(clade.branch_length for clade in tree.find_clades()):
        log.warning("WARNING: the tree has no branch lengths; it is drawn as a "
                    "cladogram.")

    log.info("Checking sample consistency...")
    vcf_samples, _, _ = read_vcf(vcf, fields=["samples"])
    vcf_samples_set = set(vcf_samples)

    common = tree_samples.intersection(vcf_samples_set)
    if not common:
        log.info(f"Tree samples (first 5): {list(tree_samples)[:5]}")
        log.info(f"VCF samples (first 5): {list(vcf_samples)[:5]}")
        die("No common samples found between Tree and VCF.")

    # Partial overlap is allowed: tips without results are labelled N/A,
    # VCF samples absent from the tree are only in the TSV output.
    missing_in_tree = vcf_samples_set - tree_samples
    missing_in_vcf = tree_samples - vcf_samples_set

    if missing_in_tree:
        log.warning(
            f"WARNING: {len(missing_in_tree)} samples in VCF are missing from "
            "the Tree."
        )
    if missing_in_vcf:
        log.warning(
            f"WARNING: {len(missing_in_vcf)} samples in Tree are missing from "
            "the VCF."
        )

    log.info("Tree validation successful.")
    return tree


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate dN/dS and annotate tree.")
    parser.add_argument("--vcf", required=True, help="Input VCF")
    parser.add_argument("--gff", required=True, help="Input GFF")
    parser.add_argument("--fasta", required=True, help="Reference FASTA")
    parser.add_argument("--nwk", required=True, help="Newick tree")
    add_out_argument(parser)
    add_keep_filtered_argument(parser)
    parser.add_argument(
        "--jobs", type=positive_int, default=default_jobs(),
        help="Worker processes (default: available CPUs minus one)",
    )
    args = parser.parse_args()
    setup_logging("selection", args)

    paths = ensure_output_dirs(args.out)

    tree = validate_tree(args.nwk, args.vcf)

    log.info("Loading reference and GFF...")
    ref_genome = load_reference_genome(args.fasta)
    genes = parse_gff(args.gff)

    genomes_data = reconstruct_genomes_from_vcf(args.vcf, ref_genome,
                                                args.keep_filtered)
    n_genes = len(genes)
    gff_contigs = dict.fromkeys(c[0]["chrom"] for c in genes.values())
    genes = genes_in_vcf_region(genes, genomes_data[0])
    if not genes:
        die(f"none of the {n_genes} GFF genes lies in the region covered by the "
            f"VCF SNPs: check that the GFF sequence ids ({first_names(gff_contigs)}) "
            f"match the VCF contigs ({first_names(genomes_data[0])}).")
    if len(genes) < n_genes:
        log.info(
            f"Using {len(genes)} of {n_genes} genes inside the region covered by "
            "the VCF."
        )
    n_partial = count_partial_codons(genes)
    if n_partial:
        log.warning(f"Warning: {n_partial} genes have a CDS length (after the phase "
                    "trim) that is not a multiple of 3; the last partial codon is "
                    "ignored.")

    results_df, errors = run_genes(ref_genome, *genomes_data, genes, args.jobs)
    report_failures(errors, len(genes))

    # Save TSV (genes with at least one difference from the reference)
    out_tsv = paths.table("tsv")
    changed_df = results_df[(results_df["pN"] > 0) | (results_df["pS"] > 0)]
    write_table(changed_df, out_tsv, sep="\t", index=False)
    log.info(f"dN/dS results saved to {out_tsv}")
    if changed_df.empty:
        log.info("No gene differs from the reference in any sample.")

    strain_df = summarise_by_strain(results_df)
    write_table(strain_df, paths.table("summary.tsv"), sep="\t")

    values = strain_df.to_dict()
    for metric, title in (
        ("dS", "Genome-wide Synonymous Divergence (dS)"),
        ("dN", "Genome-wide Non-Synonymous Divergence (dN)"),
        ("dN/dS", "Genome-wide dN/dS Ratio"),
    ):
        draw_annotated_tree(tree, values[metric], metric, title, paths)


if __name__ == "__main__":
    main()
