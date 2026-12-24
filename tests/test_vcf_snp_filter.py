"""read_vcf keeps only SNP records (indels, MNPs, '*' and ALT='.' dropped)."""

import logging

import numpy as np
import pytest

from popgen.io import _records, drop_non_snps, read_vcf

VCF_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
)

SNP_ROWS = [
    "c1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0\t1\n",
    "c1\t50\t.\tG\tT\t.\tPASS\t.\tGT\t1\t0\n",
    "c2\t70\t.\tC\tA\t.\tPASS\t.\tGT\t1\t1\n",
]
INDEL = "c1\t20\t.\tA\tAT\t.\tPASS\t.\tGT\t1\t1\n"
MNP = "c1\t30\t.\tAC\tGT\t.\tPASS\t.\tGT\t0\t1\n"
STAR = "c1\t40\t.\tA\t*\t.\tPASS\t.\tGT\t1\t0\n"
NO_ALT = "c2\t60\t.\tT\t.\t.\tPASS\t.\tGT\t0\t0\n"

FIELDS = ["samples", "calldata/GT", "variants/POS", "variants/CHROM",
          "variants/REF", "variants/ALT"]


def write_vcf(tmp_path, rows, name="t.vcf"):
    vcf = tmp_path / name
    vcf.write_text(VCF_HEADER + "".join(rows))
    return str(vcf)


def warnings_of(caplog):
    return [r for r in caplog.records if r.levelname == "WARNING"]


def mixed_rows():
    """SNP, indel, MNP, '*', SNP, ALT='.', SNP (sorted by position)."""
    return [SNP_ROWS[0], INDEL, MNP, STAR, SNP_ROWS[1], NO_ALT, SNP_ROWS[2]]


@pytest.mark.parametrize("fields", [FIELDS, "*"])
def test_mixed_vcf_keeps_only_snps_row_aligned(tmp_path, caplog, fields):
    vcf = write_vcf(tmp_path, mixed_rows())
    with caplog.at_level(logging.WARNING):
        samples, gt, callset = read_vcf(vcf, fields=fields)
    assert list(samples) == ["A", "B"]
    assert gt.shape[:2] == (3, 2)
    assert list(callset["variants/POS"]) == [10, 50, 70]
    assert list(callset["variants/CHROM"]) == ["c1", "c1", "c2"]
    assert list(callset["variants/REF"]) == ["A", "G", "C"]
    assert list(callset["variants/ALT"][:, 0]) == ["C", "T", "A"]
    assert list(callset["variants/numalt"]) == [1, 1, 1]
    assert callset["variants/is_snp"].all()
    # GT rows follow their records: POS 50 is 1/0, POS 70 is 1/1
    assert gt[1, :, 0].tolist() == [1, 0]
    assert gt[2, :, 0].tolist() == [1, 1]
    # every variant-axis array has been filtered
    for key, value in callset.items():
        if key.startswith(("variants/", "calldata/")):
            assert value.shape[0] == 3, key
    warns = warnings_of(caplog)
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert "dropped 3 non-SNP records" in msg
    assert "1 record with no ALT" in msg
    assert "3 of 7 records kept" in msg


@pytest.mark.parametrize("row, n_non_snp, n_no_alt", [
    (INDEL, 1, 0),
    (MNP, 1, 0),
    (STAR, 1, 0),
    ("c1\t40\t.\tA\tC,*\t.\tPASS\t.\tGT\t1\t2\n", 1, 0),
    (NO_ALT, 0, 1),
])
def test_each_non_snp_kind_dropped_and_counted(tmp_path, caplog, row,
                                               n_non_snp, n_no_alt):
    rows = sorted(SNP_ROWS[:2] + [row],
                  key=lambda r: (r.split("\t")[0], int(r.split("\t")[1])))
    vcf = write_vcf(tmp_path, rows)
    with caplog.at_level(logging.WARNING):
        _, gt, callset = read_vcf(vcf, fields=FIELDS)
    assert gt.shape[0] == 2
    assert list(callset["variants/POS"]) == [10, 50]
    warns = warnings_of(caplog)
    assert len(warns) == 1
    msg = warns[0].getMessage()
    assert f"dropped {n_non_snp} non-SNP record{'' if n_non_snp == 1 else 's'} " in msg
    assert f" {n_no_alt} record{'' if n_no_alt == 1 else 's'} with no ALT" in msg


def test_clean_snp_vcf_no_warning_and_no_copy(tmp_path, caplog):
    vcf = write_vcf(tmp_path, SNP_ROWS)
    with caplog.at_level(logging.WARNING):
        _, gt, callset = read_vcf(vcf, fields=FIELDS)
    assert gt.shape[0] == 3
    assert list(callset["variants/POS"]) == [10, 50, 70]
    assert warnings_of(caplog) == []
    # drop_non_snps returns the very same dict and arrays when nothing drops
    again = drop_non_snps(callset)
    assert again is callset
    for key in callset:
        assert again[key] is callset[key]


def test_drop_non_snps_without_is_snp_is_unchanged():
    callset = {"variants/numalt": np.array([0, 1])}
    assert drop_non_snps(callset) is callset


def test_multiallelic_snp_still_exits(tmp_path):
    vcf = write_vcf(tmp_path, [SNP_ROWS[0],
                               "c1\t20\t.\tA\tC,G\t.\tPASS\t.\tGT\t1\t2\n"])
    with pytest.raises(SystemExit):
        read_vcf(vcf, fields=FIELDS)


def test_multiallelic_indel_dropped_not_fatal(tmp_path, caplog):
    vcf = write_vcf(tmp_path, [SNP_ROWS[0],
                               "c1\t20\t.\tA\tAT,AG\t.\tPASS\t.\tGT\t1\t2\n"])
    with caplog.at_level(logging.WARNING):
        _, gt, callset = read_vcf(vcf, fields=FIELDS)
    assert gt.shape[0] == 1
    assert list(callset["variants/POS"]) == [10]
    assert "dropped 1 non-SNP record " in warnings_of(caplog)[0].getMessage()


def test_is_snp_added_to_requested_fields(tmp_path):
    vcf = write_vcf(tmp_path, [SNP_ROWS[0], INDEL])
    _, gt, callset = read_vcf(vcf, fields=["samples", "calldata/GT"])
    assert gt.shape[0] == 1
    assert "variants/is_snp" in callset and "variants/numalt" in callset


def test_samples_only_read_is_unfiltered_header_read(tmp_path):
    vcf = write_vcf(tmp_path, [SNP_ROWS[0], INDEL])
    samples, gt, callset = read_vcf(vcf, fields=["samples"])
    assert list(samples) == ["A", "B"] and gt is None
    assert "variants/is_snp" not in callset


@pytest.mark.parametrize("n, kind, expected", [
    (0, "", "0 records"), (1, "", "1 record"), (2, "non-SNP ", "2 non-SNP records"),
    (1, "non-SNP ", "1 non-SNP record"),
])
def test_records_pluralised(n, kind, expected):
    assert _records(n, kind) == expected


@pytest.mark.parametrize("fields", [FIELDS, ["samples", "calldata/GT"], "*"])
def test_vcf_without_any_snp_exits_with_clear_message(tmp_path, caplog, fields):
    vcf = write_vcf(tmp_path, [INDEL, MNP, STAR, NO_ALT])
    with pytest.raises(SystemExit):
        read_vcf(vcf, fields=fields)
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("no SNP records (4 records read" in m for m in errors), errors


SPLIT_A = "c1\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0\t0\n"  # second ALT of POS 10


@pytest.mark.parametrize("fields", [FIELDS, ["samples", "calldata/GT"], "*"])
def test_split_multiallelic_site_exits(tmp_path, caplog, fields):
    """A multi-allelic site split into biallelic records (bcftools norm -m-)
    passes the numalt check record by record but would be counted as two
    sites (pairwise differences inflated), so read_vcf refuses it."""
    vcf = write_vcf(tmp_path, [SNP_ROWS[0], SPLIT_A, SNP_ROWS[1], SNP_ROWS[2]])
    with pytest.raises(SystemExit):
        read_vcf(vcf, fields=fields)
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert any("1 positions have more than one SNP record (c1:10)" in m
               for m in errors), errors


def test_same_position_on_other_contig_or_indel_is_not_a_duplicate(tmp_path):
    other_contig = "c2\t10\t.\tA\tG\t.\tPASS\t.\tGT\t0\t1\n"
    indel_at_snp = "c1\t10\t.\tA\tAT\t.\tPASS\t.\tGT\t1\t1\n"
    vcf = write_vcf(tmp_path, [SNP_ROWS[0], indel_at_snp, SNP_ROWS[1],
                               other_contig, SNP_ROWS[2]])
    _, gt, callset = read_vcf(vcf, fields=["samples", "calldata/GT"])
    assert gt.shape[0] == 4
    assert list(callset["variants/POS"]) == [10, 50, 10, 70]
