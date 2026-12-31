"""
Permanent adversarial tests from the 2026-12-31 hardening audit: malformed
inputs that used to pass silently (F1-F4), --help defaults (F5), ground-truth
numerics and sample-order invariance.
"""

import numpy as np
import pandas as pd
import pytest

from conftest import PROJECT_ROOT, run_script
from popgen.dnds import count_site_types
from popgen.genotypes import distance_matrices, pairwise_differences
from popgen.io import read_vcf

DATA = PROJECT_ROOT / "examples" / "data"
VCF = DATA / "example.vcf"
META = DATA / "metadata.tsv"
FASTA = DATA / "example.fna"

VCF_HEADER = (
    "##fileformat=VCFv4.2\n"
    '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\tA\tB\n"
)
GOOD_RECORDS = (
    "c1\t10\t.\tA\tC\t.\tPASS\t.\tGT\t0\t1\n"
    "c1\t20\t.\tG\tT\t.\tPASS\t.\tGT\t1\t0\n"
    "c1\t30\t.\tC\tA\t.\tPASS\t.\tGT\t0\t1\n"
)


@pytest.fixture(scope="module")
def sel(load_script):
    return load_script("selection")


@pytest.fixture(scope="module")
def ld(load_script):
    return load_script("ld_decay")


# --- F1: reference FASTA with a UTF-8 BOM ---------------------------------

def test_bom_fasta_keeps_every_contig(sel, tmp_path):
    bom = tmp_path / "bom.fna"
    bom.write_bytes(b"\xef\xbb\xbf" + FASTA.read_bytes())
    plain = sel.load_reference_genome(str(FASTA))
    assert len(plain) >= 2
    assert sel.load_reference_genome(str(bom)) == plain


def test_fasta_without_header_exits(sel, tmp_path, caplog):
    bad = tmp_path / "bad.fna"
    bad.write_text("\nACGTACGT\n>c1\nACGT\n")
    with pytest.raises(SystemExit):
        sel.load_reference_genome(str(bad))
    assert "does not start with '>'" in caplog.text


# --- F2: truncated VCF data line ------------------------------------------

@pytest.mark.parametrize("keep_filtered", [False, True])
def test_truncated_record_exits(tmp_path, caplog, keep_filtered):
    vcf = tmp_path / "trunc.vcf"
    vcf.write_text(VCF_HEADER + GOOD_RECORDS + "c1\t50\t.\tA\n")
    with pytest.raises(SystemExit):
        read_vcf(str(vcf), fields=["samples", "calldata/GT"],
                 keep_filtered=keep_filtered)
    assert "data line 7 has 4" in caplog.text and "fields" in caplog.text
    assert "FILTER" not in caplog.text


def test_sites_only_vcf_with_eight_fields_is_not_truncated(tmp_path):
    vcf = tmp_path / "sites.vcf"
    vcf.write_text("##fileformat=VCFv4.2\n"
                   "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
                   "c1\t10\t.\tA\tC\t.\tPASS\t.\n")
    _, gt, callset = read_vcf(str(vcf), fields=["variants/POS"],
                              require_gt=False)
    assert gt is None and list(callset["variants/POS"]) == [10]


# --- F3: non-positive or unparsable POS -----------------------------------

@pytest.mark.parametrize("pos", ["XX", "0"])
def test_bad_pos_exits(tmp_path, caplog, pos):
    vcf = tmp_path / "pos.vcf"
    vcf.write_text(VCF_HEADER + GOOD_RECORDS.replace("\t20\t", f"\t{pos}\t"))
    with pytest.raises(SystemExit):
        read_vcf(str(vcf), fields=["samples", "calldata/GT", "variants/POS"])
    assert "POS" in caplog.text and "c1 record 2" in caplog.text


# --- F4 / F5: CLI ---------------------------------------------------------

def test_bin_size_gt_window_rejected(tmp_path):
    r = run_script("ld_decay", tmp_path, "--vcf", str(VCF), "--out",
                   str(tmp_path / "o"), "--window", "20000",
                   "--bin-size", "50000")
    assert r.returncode == 2
    assert "--bin-size must be <= --window" in r.stderr


@pytest.mark.parametrize("script, expected", [
    ("network", ["(default: 1.0)"]),
    ("ld_decay", ["(default: 10000)", "(default: 100)", "(default: 1.0"]),
    ("recombination", ["(default: 8)"]),
])
def test_help_states_defaults(tmp_path, script, expected):
    r = run_script(script, tmp_path, "--help")
    assert r.returncode == 0, r.stderr
    text = " ".join(r.stdout.split())
    for item in expected:
        assert item in text, (script, item)


# --- Ground truth -----------------------------------------------------------

def test_fixed_difference_populations():
    n_sites = 50
    g = np.vstack([np.zeros((4, n_sites), int), np.ones((4, n_sites), int)])
    div, diffs, compared = distance_matrices(g)
    pop = np.repeat([0, 1], 4)
    i, j = np.triu_indices(8, k=1)
    between = pop[i] != pop[j]
    assert np.all(compared == n_sites)
    assert np.all(div[between] == 1.0) and np.all(diffs[between] == n_sites)
    assert np.all(div[~between] == 0.0)


def test_all_singleton_panel():
    g = np.eye(7, dtype=int)  # sample i carries the only ALT at site i
    diffs, compared = pairwise_differences(g)
    assert np.all(diffs == 2) and np.all(compared == 7)


def test_pairwise_differences_exact_beyond_float32_chunk_precision():
    n = 120_000
    g = np.zeros((3, n), int)
    g[1:, :70_001] = 1
    diffs, compared = pairwise_differences(g)
    assert diffs.tolist() == [70_001, 70_001, 0]
    assert compared.tolist() == [n, n, n]


def test_r2_repulsion_and_orthogonal(ld):
    t = np.array([0, 0, 1, 1])
    r2 = ld.pairwise_r2(t, np.array([[1, 1, 0, 0], [0, 1, 0, 1]]))
    assert r2[0] == pytest.approx(1.0, abs=1e-12)
    assert r2[1] == pytest.approx(0.0, abs=1e-12)


def test_windowed_ld_matches_brute_force_with_missing(ld):
    rng = np.random.default_rng(11)
    n_var, n_smp, window, bin_size = 60, 25, 300, 50
    gn = rng.integers(0, 2, (n_var, n_smp))
    gn[rng.random(gn.shape) < 0.1] = -1
    pos = np.sort(rng.choice(np.arange(1, 1500), n_var, replace=False))
    s, n = ld.calculate_windowed_ld(gn, pos, window, bin_size=bin_size)[:2]
    exp_s, exp_n = np.zeros(len(s)), np.zeros(len(n))
    for i in range(n_var):
        for j in range(i + 1, n_var):
            d = pos[j] - pos[i]
            if d > window:
                break
            r = ld.pairwise_r2(gn[i], gn[j][None, :])[0]
            if not np.isnan(r):
                k = (d - 1) // bin_size
                exp_s[k] += r
                exp_n[k] += 1
    np.testing.assert_array_equal(n, exp_n)
    np.testing.assert_allclose(s, exp_s, rtol=0, atol=1e-10)


def test_ng86_ttt_sites():
    s, n = count_site_types("TTT")
    assert s == pytest.approx(1 / 3) and n == pytest.approx(8 / 3)


# --- Sample-order invariance ----------------------------------------------

def test_pairwise_differences_sample_permutation():
    rng = np.random.default_rng(3)
    g = rng.integers(-1, 2, (9, 200))
    perm = rng.permutation(9)
    d0, c0 = pairwise_differences(g)
    d1, c1 = pairwise_differences(g[perm])
    from scipy.spatial.distance import squareform
    np.testing.assert_array_equal(squareform(d1), squareform(d0)[np.ix_(perm, perm)])
    np.testing.assert_array_equal(squareform(c1), squareform(c0)[np.ix_(perm, perm)])


def _reverse_samples(src, dst):
    lines = []
    for line in src.read_text().splitlines():
        if not line.startswith("##"):
            f = line.split("\t")
            line = "\t".join(f[:9] + f[9:][::-1])
        lines.append(line)
    dst.write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module")
def reversed_vcf(tmp_path_factory):
    path = tmp_path_factory.mktemp("rev") / "rev.vcf"
    _reverse_samples(VCF, path)
    return path


def test_diversity_sample_order_invariant(tmp_path, reversed_vcf):
    for name, vcf in (("a", VCF), ("b", reversed_vcf)):
        r = run_script("diversity", tmp_path, "--vcf", str(vcf), "--meta",
                       str(META), "--out", str(tmp_path / name))
        assert r.returncode == 0, r.stdout + r.stderr
    res = tmp_path / "results"
    a = pd.read_csv(res / "a.nd.tsv", sep="\t", index_col=0)
    b = pd.read_csv(res / "b.nd.tsv", sep="\t", index_col=0)
    assert list(b.index) == list(a.index)[::-1]
    pd.testing.assert_frame_equal(b.loc[a.index, a.columns], a)


def test_ld_decay_sample_order_invariant(tmp_path, reversed_vcf):
    for name, vcf in (("a", VCF), ("b", reversed_vcf)):
        r = run_script("ld_decay", tmp_path, "--vcf", str(vcf), "--out",
                       str(tmp_path / name))
        assert r.returncode == 0, r.stdout + r.stderr
    res = tmp_path / "results"
    for table in ("ld_decay.tsv", "ld_decay.summary.tsv"):
        a = pd.read_csv(res / f"a.{table}", sep="\t")
        b = pd.read_csv(res / f"b.{table}", sep="\t")
        pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9)
