"""Blocked (matrix-product) LD decay against the per-variant pairwise_r2 loop."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def ld(load_script):
    return load_script("ld_decay")


def reference_windowed_ld(ld, gn, pos, window_bp, bin_size):
    """The pre-blocking loop: one pairwise_r2 call per variant."""
    gn = np.asarray(gn)
    pos = np.asarray(pos, dtype=np.int64)
    n_bins = max(1, -(-int(window_bp) // bin_size))
    r2_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)
    for i in range(len(pos)):
        idx_end = np.searchsorted(pos, pos[i] + window_bp, side="right")
        if idx_end <= i + 1:
            continue
        r2 = ld.pairwise_r2(gn[i], gn[i + 1 : idx_end])
        keep = ~np.isnan(r2)
        if not np.any(keep):
            continue
        dist = pos[i + 1 : idx_end][keep] - pos[i]
        bins = np.clip((dist - 1) // bin_size, 0, n_bins - 1)
        r2_sum += np.bincount(bins, weights=r2[keep], minlength=n_bins)
        n_pairs += np.bincount(bins, minlength=n_bins)
    return r2_sum, n_pairs


def random_data(seed, n_vars=150, n_samples=25, ploidy=2, window=300):
    rng = np.random.default_rng(seed)
    gn = rng.integers(0, ploidy + 1, (n_vars, n_samples))
    gn[rng.random(gn.shape) < 0.15] = -1  # missing calls
    # Uneven spacing: dense clusters, gaps wider than the window, and steps of
    # exactly `window` bp (ties at the window boundary)
    steps = rng.choice([1, 2, 7, 40, window, window, window + 1, 5 * window],
                       size=n_vars)
    pos = np.cumsum(steps) + 1
    gn[3] = 1  # monomorphic
    gn[10] = -1  # all missing
    return gn, pos


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("block_size", [1, 7, 512])
def test_blocked_matches_pairwise_loop_exactly(ld, seed, block_size):
    window, bin_size = 300, 50
    gn, pos = random_data(seed, window=window)
    expected = reference_windowed_ld(ld, gn, pos, window, bin_size)
    s, n = ld.calculate_windowed_ld(gn, pos, window, bin_size,
                                    block_size=block_size)
    assert np.array_equal(n, expected[1])
    assert np.array_equal(s, expected[0])
    assert n.sum() > 0


def test_blocked_haploid_and_window_ties(ld):
    gn, pos = random_data(4, n_vars=80, n_samples=12, ploidy=1, window=100)
    expected = reference_windowed_ld(ld, gn, pos, 100, 10)
    for block_size in (1, 7, 1000):
        s, n = ld.calculate_windowed_ld(gn, pos, 100, 10, block_size=block_size)
        assert np.array_equal(n, expected[1])
        assert np.array_equal(s, expected[0])


def test_monomorphic_and_all_missing_neighbours_excluded(ld):
    gn = np.array([
        [0, 1, 0, 1, 0, 1],
        [1, 1, 1, 1, 1, 1],  # monomorphic
        [-1, -1, -1, -1, -1, -1],  # all missing
        [1, 1, -1, -1, 0, 1],  # monomorphic among samples shared with row 4
        [1, 0, 1, 0, -1, -1],
    ])
    pos = np.array([10, 20, 30, 40, 50])
    for row in (1, 2):
        assert np.all(np.isnan(ld.pairwise_r2(gn[row], np.delete(gn, row, 0))))
    assert np.isnan(ld.pairwise_r2(gn[3], gn[4][None, :])[0])
    expected = reference_windowed_ld(ld, gn, pos, 100, 100)
    for block_size in (1, 2, 7):
        s, n = ld.calculate_windowed_ld(gn, pos, 100, 100, block_size=block_size)
        # Valid pairs: (0, 3), (0, 4); every pair with row 1 or 2, and (3, 4),
        # is NaN and excluded
        assert n.sum() == 2
        assert np.array_equal(n, expected[1])
        assert np.array_equal(s, expected[0])


def test_block_crossing_int32_positions(ld):
    """Positions near 2**31 - 1, with windows reaching past it."""
    rng = np.random.default_rng(9)
    top = 2**31 - 1
    pos = np.sort(rng.choice(np.arange(top - 5000, top + 1), 60, replace=False))
    pos = pos.astype(np.int32)
    gn = rng.integers(0, 3, (60, 15))
    gn[rng.random(gn.shape) < 0.1] = -1
    for window, bin_size in ((1000, 100), (2**31 - 1, 2**30)):
        expected = reference_windowed_ld(ld, gn, pos, window, bin_size)
        for block_size in (1, 7, 100):
            s, n = ld.calculate_windowed_ld(gn, pos, window, bin_size,
                                            block_size=block_size)
            assert np.array_equal(n, expected[1])
            assert np.array_equal(s, expected[0])
    assert expected[1].sum() > 0
