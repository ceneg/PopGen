"""read_vcf drops records whose FILTER is neither PASS nor '.' (unless
keep_filtered), and scripts accept --keep-filtered."""

import gzip
import logging

import numpy as np
import pytest

from popgen.io import read_filter_column, read_vcf

HEADER = (
    "##fileformat=VCFv4.2\n"
    "{filter_lines}"
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\tC\n"
)
DECLARED = '##FILTER=<ID=LowQual,Description="Low quality">\n'
# (POS, FILTER, genotypes of A, B, C)
RECORDS = [
    (10, "PASS", "0\t1\t1"),
    (20, ".", "1\t0\t1"),
    (30, "LowQual", "1\t1\t0"),
    (40, "PASS", "0\t0\t1"),
    (50, "LowQual;q10", "1\t0\t0"),
    (60, "q10", "0\t1\t0"),  # never declared in a ##FILTER line
    (70, ".", "1\t1\t0"),
]
FIELDS = ["samples", "calldata/GT", "variants/POS", "variants/CHROM"]


def write_vcf(path, records=RECORDS, declared=True, gz=False):
    text = HEADER.format(filter_lines=DECLARED if declared else "") + "".join(
        f"c1\t{pos}\t.\tA\tC\t.\t{flt}\t.\tGT\t{gts}\n" for pos, flt, gts in records
    )
    if gz:
        with gzip.open(path, "wt") as f:
            f.write(text)
    else:
        path.write_text(text)
    return str(path)


def warnings_of(caplog):
    return [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("fields", [FIELDS, "*"])
def test_failed_filter_records_dropped_pass_and_dot_kept(tmp_path, caplog, declared,
                                                         fields):
    vcf = write_vcf(tmp_path / "f.vcf", declared=declared)
    with caplog.at_level(logging.WARNING):
        _, gt, callset = read_vcf(vcf, fields=fields)
    # PASS (10, 40) and '.' (20, 70) kept, in order; LowQual and q10 dropped
    assert list(callset["variants/POS"]) == [10, 20, 40, 70]
    assert gt[:, :, 0].tolist() == [[0, 1, 1], [1, 0, 1], [0, 0, 1], [1, 1, 0]]
    msgs = [m for m in warnings_of(caplog) if "FILTER" in m]
    assert len(msgs) == 1
    assert "dropped 3 records" in msgs[0]
    assert "LowQual: 1" in msgs[0] and "q10: 1" in msgs[0]
    assert "4 of 7 records" in msgs[0]


@pytest.mark.filterwarnings("ignore:'PASS' FILTER header not found")
def test_scikit_allel_reads_dot_like_a_failed_filter(tmp_path):
    """Why the FILTER column is read directly: FILTER_PASS is False for '.'."""
    import allel

    vcf = write_vcf(tmp_path / "f.vcf")
    cs = allel.read_vcf(vcf, fields=["variants/FILTER_PASS"])
    assert cs["variants/FILTER_PASS"][1] == np.False_  # POS 20, FILTER '.'


def test_keep_filtered_keeps_every_record(tmp_path, caplog):
    vcf = write_vcf(tmp_path / "f.vcf")
    with caplog.at_level(logging.WARNING):
        _, gt, callset = read_vcf(vcf, fields=FIELDS, keep_filtered=True)
    assert list(callset["variants/POS"]) == [10, 20, 30, 40, 50, 60, 70]
    assert gt.shape[0] == 7
    msgs = [m for m in warnings_of(caplog) if "FILTER" in m]
    assert len(msgs) == 1 and "keeping 3 records" in msgs[0]


def test_all_pass_or_dot_gives_no_warning(tmp_path, caplog):
    records = [r for r in RECORDS if r[1] in ("PASS", ".")]
    vcf = write_vcf(tmp_path / "f.vcf", records)
    with caplog.at_level(logging.WARNING):
        _, gt, _ = read_vcf(vcf, fields=FIELDS)
    assert gt.shape[0] == 4
    assert not [m for m in warnings_of(caplog) if "FILTER" in m]


def test_gzipped_vcf(tmp_path):
    vcf = write_vcf(tmp_path / "f.vcf.gz", gz=True)
    assert read_filter_column(vcf).tolist() == [r[1] for r in RECORDS]
    _, _, callset = read_vcf(vcf, fields=FIELDS)
    assert list(callset["variants/POS"]) == [10, 20, 40, 70]


def test_all_records_filtered_exits(tmp_path):
    records = [r for r in RECORDS if r[1] not in ("PASS", ".")]
    vcf = write_vcf(tmp_path / "f.vcf", records)
    with pytest.raises(SystemExit):
        read_vcf(vcf, fields=FIELDS)
    _, gt, _ = read_vcf(vcf, fields=FIELDS, keep_filtered=True)
    assert gt.shape[0] == 3


def test_samples_only_read_skips_filter_pass(tmp_path, caplog):
    vcf = write_vcf(tmp_path / "f.vcf")
    with caplog.at_level(logging.WARNING):
        samples, _, _ = read_vcf(vcf, fields=["samples"], require_gt=False)
    assert list(samples) == ["A", "B", "C"]
    assert not [m for m in warnings_of(caplog) if "FILTER" in m]


def test_failed_duplicate_of_pass_record_is_not_a_duplicate(tmp_path):
    records = [(10, "PASS", "0\t1\t1"), (10, "LowQual", "1\t1\t0"),
               (20, "PASS", "1\t0\t1")]
    vcf = write_vcf(tmp_path / "f.vcf", records)
    _, _, callset = read_vcf(vcf, fields=FIELDS)
    assert list(callset["variants/POS"]) == [10, 20]


@pytest.mark.parametrize("script", ["diversity", "structure", "network",
                                    "ld_decay", "selection", "recombination"])
def test_every_script_has_keep_filtered(script, tmp_path):
    from conftest import run_script

    result = run_script(script, tmp_path, "--help")
    assert result.returncode == 0
    assert "--keep-filtered" in result.stdout


def test_ld_decay_keep_filtered_cli(tmp_path):
    from conftest import run_script

    vcf = write_vcf(tmp_path / "f.vcf")
    for extra, n_kept in (([], 4), (["--keep-filtered"], 7)):
        result = run_script("ld_decay", tmp_path, "--vcf", vcf, "--out",
                            tmp_path / "ld", "--min-samples", "0", *extra)
        assert result.returncode == 0, result.stdout + result.stderr
        out = result.stdout + result.stderr
        assert f"Kept {n_kept} out of {n_kept} variants" in out
