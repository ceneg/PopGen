import numpy as np
import pytest


@pytest.fixture(scope="module")
def ld(load_script):
    return load_script("ld_decay")


def test_pairwise_r2_matches_corrcoef(ld):
    rng = np.random.default_rng(0)
    t = rng.integers(0, 2, 30)
    nb = rng.integers(0, 2, (5, 30))
    expected = [np.corrcoef(t, row)[0, 1] ** 2 for row in nb]
    np.testing.assert_allclose(ld.pairwise_r2(t, nb), expected, atol=1e-12)


def test_pairwise_r2_ignores_missing(ld):
    t = np.array([0, 1, 0, 1, -1])
    nb = np.array([[0, 1, 0, 1, 0], [0, 0, 0, 0, 1]])
    r2 = ld.pairwise_r2(t, nb)
    assert r2[0] == pytest.approx(1.0)
    assert np.isnan(r2[1])  # monomorphic among shared samples


def test_half_decay_distance_first_crossing(ld):
    x = np.array([0, 100, 200, 300, 400])
    y = np.array([0.8, 0.6, 0.2, 0.5, 0.1])
    assert ld.half_decay_distance(x, y, 0.4) == pytest.approx(150.0)
    assert ld.half_decay_distance(x, y, 0.01) is None


def test_windowed_ld_bins_match_direct_means(ld):
    rng = np.random.default_rng(5)
    gn = rng.integers(0, 2, (40, 20))
    pos = np.sort(rng.choice(np.arange(1, 2000), 40, replace=False))
    s, n = ld.calculate_windowed_ld(gn, pos, 500, bin_size=100)
    dist, r2 = [], []
    for i in range(40):
        for j in range(i + 1, 40):
            if pos[j] - pos[i] <= 500:
                r = ld.pairwise_r2(gn[i], gn[j][None, :])[0]
                if not np.isnan(r):
                    dist.append(pos[j] - pos[i])
                    r2.append(r)
    dist, r2 = np.array(dist), np.array(r2)
    assert n.sum() == len(dist)
    for k in range(len(n)):
        sel = (dist > k * 100) & (dist <= (k + 1) * 100)
        assert n[k] == sel.sum()
        if sel.any():
            assert s[k] / n[k] == pytest.approx(r2[sel].mean())


def test_half_decay_none_when_peak_below_half(ld):
    """T-LD-1 (B5)."""
    # Bin centres; the curve never exceeds 0.45, so it cannot fall to it.
    x = np.arange(50, 1000, 100)
    y = np.array([0.2, 0.3, 0.35, 0.3, 0.25, 0.2, 0.2, 0.15, 0.1, 0.1])
    assert ld.half_decay_distance(x, y, 0.45) is None  # v1.01: 450
    assert ld.half_decay_distance([], [], 0.1) is None


def test_filter_variants_haploid_and_diploid(ld):
    """T-LD-3 (B2): min 2 carriers, at most 10% missing (10 samples)."""
    hap = np.full((3, 10), 0)
    hap[0, :2] = 1  # two carriers: kept
    hap[1, :1] = 1  # one carrier: dropped
    hap[2, :3] = 1
    hap[2, 9] = -1  # 1 of 10 missing: kept
    g = np.stack([hap, np.full_like(hap, -1)], axis=2)  # "x/."
    keep, gn = ld.filter_variants_min_samples(g, 2, 0.1)
    np.testing.assert_array_equal(keep, [True, False, True])
    np.testing.assert_array_equal(gn, hap)

    dip = np.zeros((3, 10, 2), dtype=int)
    dip[0, 0] = [1, 1]  # one carrier (homozygous): dropped
    dip[1, :2, 1] = 1  # two heterozygous carriers: kept
    dip[2, :2, 1] = 1
    dip[2, 8:, 0] = -1  # 2 of 10 missing: dropped
    keep, gn = ld.filter_variants_min_samples(dip, 2, 0.1)
    np.testing.assert_array_equal(keep, [False, True, False])
    assert gn[0, 0] == 2 and gn[2, 9] == -1


def test_min_samples_counts_minor_allele_carriers(ld):
    """A REF singleton (9 ALT, 1 REF) is as rare as an ALT singleton."""
    hap = np.zeros((6, 10), dtype=int)
    hap[0, 1:] = 1  # 9 ALT, 1 REF: REF singleton, dropped (kept in 1.11)
    hap[1, 2:] = 1  # 8 ALT, 2 REF: kept
    hap[2, :1] = 1  # 1 ALT, 9 REF: ALT singleton, dropped
    hap[3, :2] = 1  # 2 ALT, 8 REF: kept
    hap[4, :] = 1  # monomorphic ALT: dropped
    hap[5, 2:] = 1  # 8 ALT, 1 REF, 1 missing: one REF among the called, dropped
    hap[5, 0] = -1
    g = np.stack([hap, np.full_like(hap, -1)], axis=2)  # haploid "x/."
    keep, _ = ld.filter_variants_min_samples(g, 2, 0.1)
    np.testing.assert_array_equal(keep, [False, True, False, True, False, False])
    keep, _ = ld.filter_variants_min_samples(g, 1, 0.1)
    np.testing.assert_array_equal(keep, [True, True, True, True, False, True])

    dip = np.ones((3, 10, 2), dtype=int)
    dip[0, 0] = [0, 0]  # one REF homozygote, nine ALT homozygotes: dropped
    dip[1, :2, 0] = 0  # two heterozygotes (carry REF and ALT): kept
    dip[2, 0] = [0, 1]  # one heterozygote, one REF homozygote: kept
    dip[2, 1] = [0, 0]
    keep, _ = ld.filter_variants_min_samples(dip, 2, 0.1)
    np.testing.assert_array_equal(keep, [False, True, True])


def test_unsorted_vcf_exits(tmp_path):
    """T-LD-4 (B19)."""
    from conftest import run_script

    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\n"
    )
    body = "".join(f"c1\t{p}\t.\tA\tC\t.\tPASS\t.\tGT\t1\t1\t0\n"
                   for p in (500, 100, 300))
    vcf = tmp_path / "unsorted.vcf"
    vcf.write_text(header + body)
    result = run_script("ld_decay", tmp_path, "--vcf", vcf, "--out", tmp_path / "ld")
    assert result.returncode != 0
    assert "not sorted" in result.stdout + result.stderr


def logged_half_decay(ld, r2_sum, n_pairs, tmp_path, caplog):
    import re

    from popgen.io import ensure_output_dirs

    caplog.clear()
    with caplog.at_level("INFO", logger="ld_decay"):
        ld.plot_ld_decay(r2_sum, n_pairs, ensure_output_dirs(tmp_path / "ld"))
    found = re.findall(r"Half-decay distance: (\d+) bp", caplog.text)
    assert len(found) == 1, caplog.text
    return float(found[0])


def test_sparse_outlier_bin_does_not_move_half_decay(ld, tmp_path, caplog):
    """T-LD-2 (B5): one bin with one pair at r2 = 1 far out."""
    import pandas as pd

    centres = np.arange(100) * 100 + 50
    n_pairs = np.full(100, 500)
    # Bin means need some noise: on an exact curve LOWESS's robustness weights
    # (residual / median residual) degenerate and keep the outlier
    noise = np.random.default_rng(0).normal(0, 0.02, 100)
    r2_sum = (0.05 + 0.6 * np.exp(-centres / 1500) + noise) * n_pairs
    clean = logged_half_decay(ld, r2_sum, n_pairs, tmp_path, caplog)

    r2_sum[90], n_pairs[90] = 1.0, 1
    with_outlier = logged_half_decay(ld, r2_sum, n_pairs, tmp_path, caplog)
    assert abs(with_outlier - clean) <= 100
    table = pd.read_csv(tmp_path / "results" / "ld.ld_decay.tsv", sep="\t")
    assert list(table.columns) == ["dist", "r2", "n_pairs"]
    assert table["n_pairs"].sum() == n_pairs.sum()


def test_too_few_bins_skips_smoothing(ld, tmp_path, caplog):
    from popgen.io import ensure_output_dirs

    with caplog.at_level("INFO", logger="ld_decay"):
        ld.plot_ld_decay(np.array([0.5, 0.2]), np.array([1, 1]),
                         ensure_output_dirs(tmp_path / "ld"))
    assert "Too few bins to smooth" in caplog.text
    assert (tmp_path / "results" / "ld.ld_decay.tsv").exists()


def test_windowed_ld_int32_positions_do_not_overflow(ld):
    """VCF POS is int32: pos + window above 2**31 - 1 must not wrap."""
    gn = np.array([[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0]])
    pos = np.array([100, 200, 300], dtype=np.int32)
    s, n = ld.calculate_windowed_ld(gn, pos, 2**31 - 1, bin_size=2**30)
    assert n.sum() == 3


def decaying_blocks(n_blocks=40, n_bins=100, bin_size=100, seed=0):
    """Per-block binned r2 sums and pair counts of an exponential LD decay."""
    rng = np.random.default_rng(seed)
    centres = np.arange(n_bins) * bin_size + bin_size / 2
    block_n = rng.poisson(30, (n_blocks, n_bins))
    mean = 0.05 + 0.6 * np.exp(-centres / 1500)
    noise = rng.normal(0, 0.5, (n_blocks, n_bins)) * np.sqrt(block_n)
    block_r2 = block_n * mean + noise
    return np.clip(block_r2, 0, None), block_n


def test_bootstrap_ci_brackets_half_decay_and_is_deterministic(ld):
    block_r2, block_n = decaying_blocks()
    estimate = ld.smoothed_half_decay(block_r2.sum(axis=0), block_n.sum(axis=0))[4]
    # true curve: peak at the first bin centre (50 bp), half of it reached at
    peak = 0.05 + 0.6 * np.exp(-50 / 1500)
    true_half_decay = -1500 * np.log((peak / 2 - 0.05) / 0.6)
    assert estimate == pytest.approx(true_half_decay, rel=0.1)
    low, high, n_blocks = ld.bootstrap_half_decay(block_r2, block_n)
    assert n_blocks == 40
    assert low < estimate < high
    assert np.isfinite(high) and high - low < estimate  # informative
    assert ld.bootstrap_half_decay(block_r2, block_n) == (low, high, n_blocks)


def test_bootstrap_ci_needs_two_blocks(ld):
    block_r2, block_n = decaying_blocks(n_blocks=1)
    low, high, n_blocks = ld.bootstrap_half_decay(block_r2, block_n)
    assert np.isnan(low) and np.isnan(high) and n_blocks == 1


def test_windowed_ld_block_sums_add_up_to_totals(ld):
    rng = np.random.default_rng(3)
    gn = rng.integers(0, 2, (120, 20))
    gn[rng.random(gn.shape) < 0.05] = -1
    pos = np.sort(rng.choice(np.arange(1, 20000), 120, replace=False))
    s, n = ld.calculate_windowed_ld(gn, pos, 1000, 100)
    s_b, n_b, block_r2, block_n = ld.calculate_windowed_ld(gn, pos, 1000, 100,
                                                           block_bp=1500)
    np.testing.assert_array_equal(s_b, s)  # totals unchanged
    np.testing.assert_array_equal(n_b, n)
    assert block_r2.shape == (-(-(pos[-1] - pos[0] + 1) // 1500), 10)
    np.testing.assert_allclose(block_r2.sum(axis=0), s)
    np.testing.assert_array_equal(block_n.sum(axis=0), n)


def test_bootstrap_block_bp(ld):
    assert ld.bootstrap_block_bp(10000, 50_000_000, 100) == 50000  # <= ~1000 blocks
    assert ld.bootstrap_block_bp(10000, 5_000_000, 100) == 10000  # the window
    assert ld.bootstrap_block_bp(10000, 50_000, 100) == 2500  # >= 20 blocks
    assert ld.bootstrap_block_bp(10000, 500, 100) == 100  # >= one bin


def test_summary_reports_half_decay_ci(ld, tmp_path, caplog):
    import pandas as pd

    from popgen.io import ensure_output_dirs

    block_r2, block_n = decaying_blocks()
    with caplog.at_level("INFO", logger="ld_decay"):
        ld.plot_ld_decay(block_r2.sum(axis=0), block_n.sum(axis=0),
                         ensure_output_dirs(tmp_path / "ld"), block_r2=block_r2,
                         block_n=block_n, block_bp=2500)
    assert "Half-decay distance 95% CI (block bootstrap" in caplog.text
    summary = pd.read_csv(tmp_path / "results" / "ld.ld_decay.summary.tsv", sep="\t")
    row = summary.iloc[0]
    assert row["half_decay_ci_low"] < row["half_decay_bp"] < row["half_decay_ci_high"]
    assert row["bootstrap_replicates"] == 200 and row["bootstrap_blocks"] == 40
    table = pd.read_csv(tmp_path / "results" / "ld.ld_decay.tsv", sep="\t")
    assert list(table.columns) == ["dist", "r2", "n_pairs"]  # schema unchanged


def test_ld_decay_script_writes_summary(tmp_path):
    import pandas as pd

    from conftest import PROJECT_ROOT, run_script

    vcf = PROJECT_ROOT / "examples" / "data" / "example.vcf"
    result = run_script("ld_decay", tmp_path, "--vcf", vcf, "--out", tmp_path / "ld")
    assert result.returncode == 0, result.stdout + result.stderr
    summary = pd.read_csv(tmp_path / "results" / "ld.ld_decay.summary.tsv", sep="\t")
    assert list(summary.columns) == [
        "half_decay_bp", "half_decay_ci_low", "half_decay_ci_high",
        "max_r2_smoothed", "bootstrap_replicates", "bootstrap_blocks", "block_bp"]
    row = summary.iloc[0]
    assert row["half_decay_ci_low"] <= row["half_decay_bp"]
