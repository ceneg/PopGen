"""
Linkage disequilibrium decay: r^2 between variant pairs within a window,
averaged in distance bins, smoothed with LOWESS, and the distance at which the
smoothed curve falls to half of its maximum, with a block-bootstrap 95%
confidence interval.
"""

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from popgen.cli import (
    add_keep_filtered_argument,
    add_out_argument,
    fraction,
    non_negative_int,
    positive_int,
)
from popgen.genotypes import alt_allele_counts, contig_rows, ploidy_kind
from popgen.io import ensure_output_dirs, read_vcf, write_table
from popgen.plotting import save_figure
from popgen.runlog import setup_logging

log = logging.getLogger("ld_decay")

# Block bootstrap of the half-decay distance: fixed seed, so reruns agree
BOOTSTRAP_REPLICATES = 200
BOOTSTRAP_SEED = 42
# Blocks are --window long, shortened to give at least MIN_BLOCKS blocks and
# lengthened to give at most about MAX_BLOCKS (memory: blocks x bins)
MIN_BLOCKS = 20
MAX_BLOCKS = 1000


def filter_variants_min_samples(
    gt, min_samples: int = 2, missing_threshold: float = 0.1
) -> tuple[np.ndarray, np.ndarray]:
    """
    Keep variants whose minor allele is carried by at least ``min_samples``
    called samples and with at most ``missing_threshold`` missing calls.

    The minor-allele carrier count is min(ALT carriers, REF carriers) among
    the called samples: an ALT carrier has at least one ALT allele, a REF
    carrier at least one REF allele (a diploid heterozygote counts for both).
    So a site with one REF sample among nine ALT samples is a singleton,
    like one ALT sample among nine REF samples.

    Returns:
        tuple: (boolean keep mask, (n_variants, n_samples) allele counts from
        ``genotypes.alt_allele_counts``, -1 = missing).
    """
    gn = alt_allele_counts(gt)
    called = gn >= 0
    g = np.asarray(gt)
    ploidy = 1 if ploidy_kind(g) == "haploid" else g.shape[2]  # max ALT count
    alt_carriers = (gn > 0).sum(axis=1)
    ref_carriers = (called & (gn < ploidy)).sum(axis=1)
    pass_min_samples = np.minimum(alt_carriers, ref_carriers) >= min_samples
    pass_missing = (~called).mean(axis=1) <= missing_threshold

    keep = pass_min_samples & pass_missing
    log.info(f"Filtering: minor-allele carriers >= {min_samples}, "
             f"missing <= {missing_threshold}")
    log.info(f"Kept {np.sum(keep)} out of {len(keep)} variants.")

    return keep, gn


def pairwise_r2(target, neighbors) -> np.ndarray:
    """
    Squared Pearson correlation between one variant and each neighbour,
    using only samples called (>= 0) at both variants.

    Args:
        target: (n_samples,) allele counts, negative = missing.
        neighbors: (n_neighbors, n_samples) allele counts, negative = missing.

    Returns:
        (n_neighbors,) array of r^2; NaN where either variant is monomorphic
        among the shared samples.
    """
    target = np.asarray(target, dtype=float)
    neighbors = np.asarray(neighbors, dtype=float)
    valid = (target >= 0)[None, :] & (neighbors >= 0)
    t = np.where(valid, target[None, :], 0.0)
    u = np.where(valid, neighbors, 0.0)

    n = valid.sum(axis=1)
    sx, sy = t.sum(axis=1), u.sum(axis=1)
    cov = n * (t * u).sum(axis=1) - sx * sy
    var_x = n * (t * t).sum(axis=1) - sx**2
    var_y = n * (u * u).sum(axis=1) - sy**2

    denom = var_x * var_y
    ok = denom > 1e-12
    r2 = np.full(len(neighbors), np.nan)
    r2[ok] = cov[ok] ** 2 / denom[ok]
    return r2


def _called_arrays(gn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """float64 (called mask V, values T with missing set to 0, T**2)."""
    g = np.asarray(gn, dtype=float)
    v = (g >= 0).astype(float)
    t = np.where(g >= 0, g, 0.0)
    return v, t, t * t


# Upper bound on block rows x neighbour columns per float64 matrix (32 MB)
_BLOCK_ELEMENTS = 1 << 22


def calculate_windowed_ld(
    gt, pos: np.ndarray, window_bp: int, bin_size: int = 100,
    block_size: int = 512, block_bp: int | None = None,
) -> tuple[np.ndarray, ...]:
    """
    Pairwise r^2 for variants within window_bp, accumulated into distance bins
    (memory stays proportional to the number of bins, not of pairs).

    Bin k holds distances in (k * bin_size, (k + 1) * bin_size].

    Rows are processed in blocks of up to ``block_size`` variants: the
    pairwise-complete sums (n, sx, sy, sxy, sxx, syy) of ``pairwise_r2`` come
    from float64 matrix products. They are sums of small integers, hence
    exact, so r^2 is bit-identical to ``pairwise_r2``; bins are accumulated
    row by row in the same order, so the totals are bit-identical too.

    With ``block_bp``, every pair is also added to the genomic block of its
    first variant, block b covering positions [pos[0] + b * block_bp,
    pos[0] + (b + 1) * block_bp), for the bootstrap
    (``bootstrap_half_decay``); the totals are unchanged.

    Returns:
        tuple: (r2_sum, n_pairs) arrays indexed by bin; with ``block_bp``,
        also (block_r2, block_n), (n_blocks, n_bins) arrays of the same sums
        per block.
    """
    log.info(f"Calculating pairwise LD (window={window_bp} bp)...")
    gn = np.asarray(gt)
    pos = np.asarray(pos, dtype=np.int64)  # VCF POS is int32: pos + window overflows
    window_bp = int(window_bp)

    n_bins = max(1, -(-window_bp // bin_size))
    r2_sum = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=np.int64)
    if block_bp is not None:
        block_of = (pos - pos[0]) // int(block_bp) if len(pos) else pos
        n_blocks = int(block_of[-1]) + 1 if len(pos) else 0
        block_r2 = np.zeros((n_blocks, n_bins))
        block_n = np.zeros((n_blocks, n_bins), dtype=np.int64)

    n_vars = len(pos)
    next_report = 1000
    i0 = 0
    while i0 < n_vars:
        # Shrink the block where windows are dense, to bound memory
        span0 = int(np.searchsorted(pos, pos[i0] + window_bp, side="right")) - i0
        b = max(1, min(int(block_size), _BLOCK_ELEMENTS // max(span0, 1)))
        i1 = min(i0 + b, n_vars)
        j1 = int(np.searchsorted(pos, pos[i1 - 1] + window_bp, side="right"))
        if j1 <= i0 + 1:
            i0 = i1
            continue

        vb, tb, t2b = _called_arrays(gn[i0:i1])
        vn, tn, t2n = _called_arrays(gn[i0:j1])
        n = vb @ vn.T
        sx = tb @ vn.T
        sy = vb @ tn.T
        cov = n * (tb @ tn.T) - sx * sy
        var_x = n * (t2b @ vn.T) - sx**2
        var_y = n * (vb @ t2n.T) - sy**2
        denom = var_x * var_y

        rows = np.arange(i0, i1)[:, None]
        cols = np.arange(i0, j1)[None, :]
        dist = pos[i0:j1][None, :] - pos[i0:i1][:, None]
        ok = (cols > rows) & (dist <= window_bp) & (denom > 1e-12)
        r2 = np.zeros_like(denom)
        r2[ok] = cov[ok] ** 2 / denom[ok]
        bins = np.clip((dist - 1) // bin_size, 0, n_bins - 1)

        for k in range(i1 - i0):
            keep = ok[k]
            if not keep.any():
                continue
            row_bins = bins[k, keep]
            row_r2 = np.bincount(row_bins, weights=r2[k, keep], minlength=n_bins)
            row_n = np.bincount(row_bins, minlength=n_bins)
            r2_sum += row_r2
            n_pairs += row_n
            if block_bp is not None:
                block_r2[block_of[i0 + k]] += row_r2
                block_n[block_of[i0 + k]] += row_n

        if i1 >= next_report and i1 < n_vars:
            log.info(f"Processed {i1}/{n_vars} variants...")
            next_report = (i1 // 1000 + 1) * 1000
        i0 = i1

    log.info("Calculation complete.")
    if block_bp is not None:
        return r2_sum, n_pairs, block_r2, block_n
    return r2_sum, n_pairs


def bootstrap_block_bp(window_bp: int, total_span: int, bin_size: int) -> int:
    """
    Bootstrap block length: ``window_bp`` (pairs mostly stay within a block),
    shortened to give at least MIN_BLOCKS blocks over ``total_span`` bp,
    lengthened to give at most about MAX_BLOCKS, and at least ``bin_size``.
    """
    block = min(int(window_bp), -(-int(total_span) // MIN_BLOCKS))
    block = max(block, -(-int(total_span) // MAX_BLOCKS), int(bin_size), 1)
    return int(block)


def half_decay_distance(x, y, half: float) -> float | None:
    """
    Distance at which the curve (x ascending) first falls to ``half`` after
    its maximum, linearly interpolated. None if it never does, or if the
    maximum is not above ``half`` (nothing to decay from; interpolating there
    would extrapolate on the rising side of the peak).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return None
    peak = int(np.argmax(y))
    if y[peak] <= half:
        return None
    below = np.nonzero(y[peak:] <= half)[0]
    if len(below) == 0:
        return None
    j = peak + below[0]
    if j == 0 or y[j] == y[j - 1]:
        return float(x[j])
    return float(x[j - 1] + (half - y[j - 1]) * (x[j] - x[j - 1]) / (y[j] - y[j - 1]))


def smooth_lowess(x, y, frac: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """LOWESS smooth of y on x; returns the sorted x and smoothed y."""
    z = sm.nonparametric.lowess(y, x, frac=frac)
    return z[:, 0], z[:, 1]


def smoothed_half_decay(r2_sum, n_pairs, bin_size: int = 100):
    """
    Half-decay distance of binned r^2 sums: LOWESS (frac 0.1) of the bin
    means, then the first distance after the maximum at which the smoothed
    curve falls to half of its maximum.

    Returns:
        tuple: (binned table, sorted x, smoothed y, half of the smoothed
        maximum, distance or None), or None if there are fewer than 3 bins.
        The distance is None unless it lies in (0, last bin's upper edge).
    """
    binned = binned_means(r2_sum, n_pairs, bin_size)
    if len(binned) < 3:
        return None
    sx, sy = smooth_lowess(binned["dist"], binned["r2"], frac=0.1)
    half_r2 = float(sy.max()) / 2
    dist = half_decay_distance(sx, sy, half_r2)
    max_dist = binned["dist"].max() + bin_size / 2
    if dist is not None and not 0 < dist < max_dist:
        dist = None
    return binned, sx, sy, half_r2, dist


def bootstrap_half_decay(
    block_r2, block_n, bin_size: int = 100,
    n_boot: int = BOOTSTRAP_REPLICATES, seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, int]:
    """
    Block-bootstrap 95% percentile interval of the half-decay distance.

    Each replicate draws the genomic blocks with replacement, sums their
    binned r^2 sums and pair counts, and repeats ``smoothed_half_decay``.
    A replicate that does not decay within the window counts as infinitely
    far, so the upper bound can be inf (LD extends beyond the window).

    Args:
        block_r2, block_n: (n_blocks, n_bins) per-block sums from
            ``calculate_windowed_ld(..., block_bp=...)``.

    Returns:
        tuple: (low, high, number of blocks with pairs); (nan, nan, n) with
        fewer than 2 such blocks.
    """
    block_r2 = np.asarray(block_r2, dtype=float)
    block_n = np.asarray(block_n)
    used = block_n.sum(axis=1) > 0
    block_r2, block_n = block_r2[used], block_n[used]
    n_blocks = len(block_n)
    if n_blocks < 2:
        return np.nan, np.nan, n_blocks
    rng = np.random.default_rng(seed)
    # Multiplicity of every block in every replicate
    counts = rng.multinomial(n_blocks, np.full(n_blocks, 1 / n_blocks), size=n_boot)
    rep_r2 = counts @ block_r2
    rep_n = counts @ block_n
    dists = np.full(n_boot, np.inf)
    for b in range(n_boot):
        result = smoothed_half_decay(rep_r2[b], rep_n[b], bin_size)
        if result is not None and result[4] is not None:
            dists[b] = result[4]
    # Interpolating between two infinite order statistics gives inf - inf = nan
    with np.errstate(invalid="ignore"):
        low, high = np.nan_to_num(np.percentile(dists, [2.5, 97.5]), nan=np.inf)
    return float(low), float(high), n_blocks


def binned_means(r2_sum, n_pairs, bin_size: int = 100) -> pd.DataFrame:
    """
    Mean r^2 per non-empty bin, at the bin centre (columns dist, r2, n_pairs:
    the number of SNP pairs in the bin).
    """
    filled = np.flatnonzero(n_pairs)
    return pd.DataFrame(
        {
            "dist": filled * bin_size + bin_size / 2,
            "r2": r2_sum[filled] / n_pairs[filled],
            "n_pairs": np.asarray(n_pairs)[filled].astype(np.int64),
        }
    )


def plot_ld_decay(r2_sum, n_pairs, paths, bin_size: int = 100,
                  block_r2=None, block_n=None, block_bp=None) -> None:
    """
    Plot the binned mean r^2 with the half-decay distance of its LOWESS curve,
    and write the binned values to ``<prefix>.ld_decay.tsv`` and the
    half-decay distance to ``<prefix>.ld_decay.summary.tsv``.

    The threshold is half of the smoothed curve's maximum, so one sparse bin
    (few pairs, r^2 near 1) cannot lift it above the curve. With per-block
    sums (``block_r2``, ``block_n``) and a finite half-decay distance, its
    block-bootstrap 95% interval is logged, written and shaded.
    """
    log.info("Binning and plotting...")

    binned = binned_means(r2_sum, n_pairs, bin_size)
    summary = {"half_decay_bp": np.nan, "half_decay_ci_low": np.nan,
               "half_decay_ci_high": np.nan, "max_r2_smoothed": np.nan,
               "bootstrap_replicates": 0, "bootstrap_blocks": 0,
               "block_bp": np.nan if block_bp is None else int(block_bp)}

    plt.figure(figsize=(10, 6))

    plt.scatter(
        binned["dist"],
        binned["r2"],
        alpha=0.5,
        color="gray",
        s=10,
        label="Mean $r^2$ (Binned)",
    )

    estimate = smoothed_half_decay(r2_sum, n_pairs, bin_size)
    if estimate is None:
        log.info(f"Too few bins to smooth ({len(binned)}); no half-decay distance.")
    else:
        _, sx, sy, half_r2, intersect_dist = estimate
        max_r2 = 2 * half_r2
        summary["max_r2_smoothed"] = max_r2
        log.info(f"Maximum r^2: smoothed {max_r2:.3f}, raw bins "
                 f"{binned['r2'].max():.3f}")

        plt.axhline(half_r2, color="blue", linestyle="--", alpha=0.7)

        if intersect_dist is not None:
            summary["half_decay_bp"] = intersect_dist
            plt.axvline(intersect_dist, color="blue", linestyle="--", alpha=0.7)
            plt.text(
                intersect_dist,
                half_r2 + 0.05,
                f"{intersect_dist:.0f} bp",
                color="blue",
                fontweight="bold",
            )
            log.info(f"Half-decay distance: {intersect_dist:.0f} bp")
            if block_r2 is not None:
                low, high, n_blocks = bootstrap_half_decay(block_r2, block_n,
                                                           bin_size)
                summary["bootstrap_blocks"] = n_blocks
                if np.isnan(low):
                    log.info(f"Half-decay 95% CI not computed: pairs in "
                             f"{n_blocks} genomic block(s), need >= 2.")
                else:
                    summary.update(half_decay_ci_low=low, half_decay_ci_high=high,
                                   bootstrap_replicates=BOOTSTRAP_REPLICATES)
                    high_text = (f"{high:.0f} bp" if np.isfinite(high)
                                 else "beyond the window")
                    log.info(
                        f"Half-decay distance 95% CI (block bootstrap, "
                        f"{BOOTSTRAP_REPLICATES} replicates of {n_blocks} "
                        f"blocks of {block_bp} bp, seed {BOOTSTRAP_SEED}): "
                        f"{low:.0f} bp - {high_text}"
                    )
                    plt.axvspan(low, min(high, binned["dist"].max() + bin_size / 2),
                                color="blue", alpha=0.1)
        else:
            log.info(
                "Smoothed curve does not decay to half of its maximum r^2 "
                f"(max {max_r2:.3f}, {sy[-1]:.3f} at {sx[-1]:.0f} bp): LD extends "
                "beyond the window; a larger --window may reach it."
            )

    plt.xlabel("Distance (bp)")
    plt.ylabel("Linkage Disequilibrium ($r^2$)")
    plt.title("LD Decay")
    plt.ylim(bottom=0.0)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    save_figure(plt.gcf(), paths, "ld_decay")

    write_table(binned[["dist", "r2", "n_pairs"]], paths.table("ld_decay.tsv"),
                sep="\t", index=False)
    write_table(pd.DataFrame([summary]), paths.table("ld_decay.summary.tsv"),
                sep="\t", index=False, na_rep="NA")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate and visualize LD decay.")
    parser.add_argument("--vcf", required=True, help="Input VCF")
    add_out_argument(parser)
    add_keep_filtered_argument(parser)
    parser.add_argument(
        "--window", type=positive_int, default=10000,
        help="Max distance (bp) for LD calculation (default: 10000)",
    )
    parser.add_argument(
        "--bin-size", type=positive_int, default=100,
        help="Bin size (bp) for plotting; at most --window (default: 100)",
    )
    parser.add_argument(
        "--min-samples", type=non_negative_int, default=2,
        help="Min number of called samples carrying the minor allele, i.e. "
        "min(samples with ALT, samples with REF) (default 2: drops singletons "
        "of either allele)",
    )
    parser.add_argument(
        "--subset",
        type=fraction,
        default=1.0,
        help="Fraction (0-1] of variants to keep, drawn at random (seed 42); "
        "unlike recombination.py --subset, which keeps every n-th SNP "
        "(default: 1.0, all variants)",
    )
    args = parser.parse_args()
    if args.bin_size > args.window:
        parser.error("--bin-size must be <= --window")
    setup_logging("ld_decay", args)

    paths = ensure_output_dirs(args.out)
    samples, gt_array, callset = read_vcf(
        args.vcf, fields=["samples", "calldata/GT", "variants/POS", "variants/CHROM"],
        keep_filtered=args.keep_filtered,
    )

    # Unsorted input is an error whether or not its variants pass the filters
    contig_rows(callset["variants/CHROM"], callset["variants/POS"], "error")
    keep, gn = filter_variants_min_samples(gt_array, args.min_samples)
    gn = gn[keep]
    pos = callset["variants/POS"][keep]
    chrom = callset["variants/CHROM"][keep]

    if args.subset < 1.0:
        n_keep = int(len(gn) * args.subset)
        rng = np.random.default_rng(42)  # reproducible subset
        indices = np.sort(rng.choice(len(gn), n_keep, replace=False))
        gn = gn[indices]
        pos = pos[indices]
        chrom = chrom[indices]
        log.info(f"Subsampled to {len(gn)} variants.")

    # Pairs are formed within each contig only (contigs in VCF order)
    by_contig = contig_rows(chrom, pos, "error")
    total_span = sum(int(pos[rows][-1]) - int(pos[rows][0]) + 1
                     for rows in by_contig.values() if len(rows))
    block_bp = bootstrap_block_bp(args.window, total_span, args.bin_size)
    r2_sum, n_pairs = None, None
    block_r2, block_n = [], []
    for c, rows in by_contig.items():
        c_gt = gn[rows]
        c_pos = pos[rows]

        if len(c_pos) < 2:
            continue

        log.info(f"Processing Chromosome {c} ({len(c_pos)} variants)...")
        s, n, b_r2, b_n = calculate_windowed_ld(c_gt, c_pos, args.window,
                                                args.bin_size, block_bp=block_bp)
        block_r2.append(b_r2)
        block_n.append(b_n)
        r2_sum = s if r2_sum is None else r2_sum + s
        n_pairs = n if n_pairs is None else n_pairs + n

    if n_pairs is not None and n_pairs.sum():
        log.info(f"Total pairs calculated: {n_pairs.sum()}")
        plot_ld_decay(r2_sum, n_pairs, paths, args.bin_size,
                      block_r2=np.vstack(block_r2), block_n=np.vstack(block_n),
                      block_bp=block_bp)
    else:
        log.info("No LD pairs found.")


if __name__ == "__main__":
    main()
