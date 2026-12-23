"""
dN/dS counts from only the changed codons (``dnds.pairwise_counts_from_changes``
and ``selection.gene_codon_changes``) against the full-sequence path
(``calculate_pairwise_dnds`` on ``build_gene_sequences``).
"""

import random
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from popgen.dnds import (
    calculate_pairwise_dnds,
    count_differences,
    count_site_types,
    get_codon_table,
    pairwise_counts_from_changes,
    reference_totals,
)

STOPS = ("TAA", "TAG", "TGA")
SENSE = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT"
         if a + b + c not in STOPS]


@pytest.fixture(scope="module")
def sel(load_script):
    return load_script("selection")


def random_pair(rng, n_codons):
    """Random reference (with stops and N) and a sample with multi-hit codons."""
    ref = []
    for _ in range(n_codons):
        r = rng.random()
        if r < 0.05:
            ref.append(rng.choice(STOPS))
        elif r < 0.08:
            c = list(rng.choice(SENSE))
            c[rng.randrange(3)] = "N"
            ref.append("".join(c))
        else:
            ref.append(rng.choice(SENSE))
    changed = {}
    for i in rng.sample(range(n_codons), k=rng.randint(0, n_codons // 2)):
        codon = list(ref[i])
        for pos in rng.sample(range(3), k=rng.choice((1, 1, 2, 3))):
            codon[pos] = rng.choice("ACGTN" if rng.random() < 0.1 else "ACGT")
        changed[i] = "".join(codon)
    # Stop codons in the sample too
    for i in rng.sample(range(n_codons), k=min(2, n_codons)):
        changed[i] = rng.choice(STOPS)
    sample = list(ref)
    for i, c in changed.items():
        sample[i] = c
    return "".join(ref), "".join(sample), changed


@pytest.mark.parametrize("seed", range(40))
def test_matches_full_sequence_path(seed):
    rng = random.Random(seed)
    ref_seq, sample_seq, changed = random_pair(rng, rng.randint(1, 120))
    # A trailing partial codon is ignored by both paths
    tail = rng.choice(("", "A", "GT"))
    ref_seq, sample_seq = ref_seq + tail, sample_seq + tail[::-1]
    want = calculate_pairwise_dnds(ref_seq, sample_seq)
    ref = reference_totals(ref_seq)
    exact = pairwise_counts_from_changes(ref.codons, ref, changed)
    np.testing.assert_allclose(exact, want, rtol=1e-12, atol=1e-12)
    legacy = pairwise_counts_from_changes(ref.codons, ref, changed, exact=False)
    assert legacy == want  # same float summation order: bit-for-bit


def test_multi_hit_codons_and_two_or_three_changes():
    # Two- and three-position changes, one with every pathway through a stop
    ref_seq = "TTT" "TGG" "CAT" "AAA" "TTG"
    changed = {0: "TCC", 1: "TAA", 2: "GTA", 3: "TAG", 4: "TAA"}
    sample_seq = "TCC" "TAA" "GTA" "TAG" "TAA"
    ref = reference_totals(ref_seq)
    for exact in (True, False):
        got = pairwise_counts_from_changes(ref.codons, ref, changed, exact=exact)
        np.testing.assert_allclose(got, calculate_pairwise_dnds(ref_seq, sample_seq),
                                   rtol=1e-12, atol=1e-12)
    # Only codon 0 (two changes) and codon 2 (three changes) are counted
    full = calculate_pairwise_dnds("TTTCAT", "TCCGTA")
    np.testing.assert_allclose(got[2:4], full[2:4], rtol=1e-12)


def fraction_counts(ref_seq, sample_seq):
    """Exact (N_diff, S_diff, N_sites, S_sites) as Fractions."""
    table = get_codon_table()
    s_sites = n_sites = s_diff = n_diff = Fraction(0)
    for i in range(0, len(ref_seq) - len(ref_seq) % 3, 3):
        c1, c2 = ref_seq[i : i + 3], sample_seq[i : i + 3]
        if not (set(c1 + c2) <= set("ACGT")):
            continue
        if c1 not in table.forward_table or c2 not in table.forward_table:
            continue
        diff = count_differences(c1, c2, table)
        if diff is None:
            continue
        s1, n1 = (Fraction(x).limit_denominator(6) for x in count_site_types(c1, table))
        s2, n2 = (Fraction(x).limit_denominator(6) for x in count_site_types(c2, table))
        s_sites += (s1 + s2) / 2
        n_sites += (n1 + n2) / 2
        s_diff += Fraction(diff[0]).limit_denominator(60)
        n_diff += Fraction(diff[1]).limit_denominator(60)
    return n_diff, s_diff, n_sites, s_sites


def test_integer_accumulation_is_exact_and_order_independent():
    rng = random.Random(7)
    ref_seq, sample_seq, changed = random_pair(rng, 300)
    ref = reference_totals(ref_seq)
    got = pairwise_counts_from_changes(ref.codons, ref, changed)
    want = fraction_counts(ref_seq, sample_seq)
    assert got[2:] == tuple(float(x) for x in want)  # correctly rounded
    reordered = dict(sorted(changed.items(), reverse=True))
    assert pairwise_counts_from_changes(ref.codons, ref, reordered) == got


def test_small_case_by_hand():
    # TTT (Phe) -> TTC (Phe): one synonymous difference.
    # TTT sites S = 1/3, N = 8/3; TTC the same. CCT unchanged: S = 1, N = 2.
    ref = reference_totals("TTTCCT")
    got = pairwise_counts_from_changes(ref.codons, ref, {0: "TTC"})
    assert got[2:] == (0.0, 1.0, float(Fraction(8, 3) + 2), float(Fraction(1, 3) + 1))


def variants(pos, gt, alleles):
    return {"pos": np.array(pos), "gt": np.array(gt), "alleles": np.array(alleles)}


def cds(start, end, strand="+", phase=0):
    return {"chrom": "c1", "start": start, "end": end, "strand": strand,
            "phase": phase}


def counts_old(sel, ref_seq, cds_list, v, n):
    r, seqs = sel.build_gene_sequences(ref_seq, cds_list, v, n)
    return [calculate_pairwise_dnds(r, s) for s in seqs]


def counts_new(sel, ref_seq, cds_list, v, n, exact=True):
    r, changes = sel.gene_codon_changes(ref_seq, cds_list, v, n)
    ref = reference_totals(r)
    return [pairwise_counts_from_changes(ref.codons, ref, dict(c), exact=exact)
            for c in changes]


@pytest.mark.parametrize("phase", [1, 2])
def test_minus_strand_snp_in_dropped_partial_codon(sel, phase):
    rng = random.Random(phase)
    ref_seq = "".join(rng.choice("ACGT") for _ in range(40))
    cds_list = [cds(2, 14, "-"), cds(20, 33 + phase, "-", phase=phase)]
    # The 5' end of a minus-strand gene is the right-most base: the last
    # ``phase`` bases of the right-most CDS are dropped.
    pos = 33 + phase - 1
    alt = "A" if ref_seq[pos] != "A" else "C"
    v = variants([pos], [[1, -1]], [[ref_seq[pos], alt]])
    r, changes = sel.gene_codon_changes(ref_seq, cds_list, v, 2)
    assert changes == [(), ()]
    assert r == sel.build_gene_sequences(ref_seq, cds_list, None, 1)[0]
    no_snp = counts_new(sel, ref_seq, cds_list, None, 2)
    assert counts_new(sel, ref_seq, cds_list, v, 2) == no_snp
    assert counts_old(sel, ref_seq, cds_list, v, 2) == counts_new(
        sel, ref_seq, cds_list, None, 2, exact=False)


def test_minus_strand_snp_maps_to_complemented_codon(sel):
    # Same gene as test_selection's minus-strand two-exon case
    ref_seq = "CCATGCTTNNNNGACCATACCC"
    exons = [cds(2, 8, "-", phase=0), cds(12, 20, "-", phase=2)]
    v = variants([4], [[1, 0]], [["G", "A"]])
    r, changes = sel.gene_codon_changes(ref_seq, exons, v, 2)
    assert r == "ATGGTCAAGCAT"
    assert changes == [((3, "TAT"),), ()]


def test_missing_call_removes_only_its_codon(sel):
    # Codons ATG GCC TTT AAA; sample 0 misses the call in codon 1, sample 1
    # has a synonymous SNP in codon 2 and the reference call in codon 1.
    ref_seq = "ATGGCCTTTAAA"
    v = variants([4, 8], [[-1, 0], [0, 1]], [["C", "T"], ["T", "C"]])
    r, changes = sel.gene_codon_changes(ref_seq, [cds(0, 12)], v, 2)
    assert changes == [((1, "GNC"),), ((2, "TTC"),)]
    full = calculate_pairwise_dnds(r, r)
    gcc = count_site_types("GCC", get_codon_table())
    missing, snp = counts_new(sel, ref_seq, [cds(0, 12)], v, 2)
    assert missing[2:4] == (0.0, 0.0)
    assert missing[4] == pytest.approx(full[4] - gcc[1], abs=1e-12)
    assert missing[5] == pytest.approx(full[5] - gcc[0], abs=1e-12)
    assert snp[3] == 1.0 and snp[2] == 0.0
    assert snp[4:] == pytest.approx(calculate_pairwise_dnds(r, "ATGGCCTTCAAA")[4:])
    assert counts_old(sel, ref_seq, [cds(0, 12)], v, 2) == counts_new(
        sel, ref_seq, [cds(0, 12)], v, 2, exact=False)


@pytest.mark.parametrize("seed", range(30))
def test_random_genes_match_build_gene_sequences(sel, seed):
    """Both strands, phases 0-2, several exons, missing calls, multi-allelic."""
    rng = random.Random(seed)
    contig = "".join(rng.choice("ACGT") for _ in range(400))
    strand = rng.choice("+-")
    starts = sorted(rng.sample(range(0, 380, 20), k=rng.randint(1, 4)))
    cds_list = [cds(s, s + rng.randint(5, 19), strand, phase=rng.randint(0, 2))
                for s in starts]
    n_samples = 6
    pos = sorted(rng.sample(range(400), k=60))
    gt = [[rng.choice((0, 0, 0, 1, 2, -1)) for _ in range(n_samples)] for _ in pos]
    alleles = [[contig[p]] + rng.sample([b for b in "ACGT" if b != contig[p]], 2)
               for p in pos]
    v = variants(pos, gt, alleles)
    r_old, seqs = sel.build_gene_sequences(contig, cds_list, v, n_samples)
    r_new, changes = sel.gene_codon_changes(contig, cds_list, v, n_samples)
    assert r_new == r_old
    n_full = len(r_old) // 3 * 3
    for s, ch in zip(seqs, changes):
        rebuilt = list(r_old[:n_full])
        for ci, codon in ch:
            rebuilt[3 * ci : 3 * ci + 3] = codon
        assert "".join(rebuilt) == s[:n_full]
    old = counts_old(sel, contig, cds_list, v, n_samples)
    assert counts_new(sel, contig, cds_list, v, n_samples, exact=False) == old
    np.testing.assert_allclose(counts_new(sel, contig, cds_list, v, n_samples),
                               old, rtol=1e-12, atol=1e-12)


@pytest.fixture(scope="module")
def example_inputs(sel):
    from conftest import PROJECT_ROOT

    data = PROJECT_ROOT / "examples" / "data"
    ref_genome = sel.load_reference_genome(str(data / "example.fna"))
    genes = sel.parse_gff(str(data / "example.gff"))
    variants_by_chrom, samples = sel.reconstruct_genomes_from_vcf(
        str(data / "example.vcf"), ref_genome)
    genes = sel.genes_in_vcf_region(genes, variants_by_chrom)
    return ref_genome, variants_by_chrom, samples, genes


# The pool forks inside pytest, whose process already runs threads (BLAS);
# Python 3.12+ warns about that. The scripts fork the same way (ADR-4).
@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded")
def test_jobs_deterministic_and_match_full_sequence_path(sel, example_inputs):
    ref_genome, variants_by_chrom, samples, genes = example_inputs
    one, err1 = sel.run_genes(ref_genome, variants_by_chrom, samples, genes, 1)
    many, err3 = sel.run_genes(ref_genome, variants_by_chrom, samples, genes, 3)
    assert not err1 and not err3
    pd.testing.assert_frame_equal(one, many, check_exact=True)

    # Old path: full sequences through calculate_pairwise_dnds
    rows = []
    for gene_id, cds_list in genes.items():
        chrom = cds_list[0]["chrom"]
        for counts in counts_old(sel, ref_genome[chrom], cds_list,
                                 variants_by_chrom.get(chrom), len(samples)):
            rows.append(counts)
    cols = ["pN", "pS", "N_diff", "S_diff", "N_sites", "S_sites"]
    old = np.array(rows)
    np.testing.assert_array_equal(one[cols].to_numpy(), old)  # exact=False

    # Exact accumulation: per-gene and pooled outputs within 1e-12
    exact = np.array([c for gene_id, cds_list in genes.items()
                      for c in counts_new(sel, ref_genome[cds_list[0]["chrom"]],
                                          cds_list,
                                          variants_by_chrom.get(cds_list[0]["chrom"]),
                                          len(samples))])
    np.testing.assert_allclose(exact, old, rtol=1e-12, atol=1e-12)
    pooled_old = pd.DataFrame(old, columns=cols).assign(strain=one["strain"])
    pooled_new = pd.DataFrame(exact, columns=cols).assign(strain=one["strain"])
    count_cols = ["N_diff", "S_diff", "N_sites", "S_sites"]
    np.testing.assert_allclose(
        pooled_new.groupby("strain")[count_cols].sum().to_numpy(),
        pooled_old.groupby("strain")[count_cols].sum().to_numpy(), rtol=1e-12)
