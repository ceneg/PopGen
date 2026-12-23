"""Nei-Gojobori (1986) synonymous / non-synonymous site and difference counts."""

import functools
import itertools
from typing import NamedTuple

import numpy as np
from Bio.Data import CodonTable

VALID_BASES = frozenset("ACGT")


def get_codon_table(genetic_code=1):
    """
    Get the codon table for a given genetic code.
    Defaults to Standard (1).
    """
    return CodonTable.unambiguous_dna_by_id[genetic_code]


def count_site_types(codon, table=None):
    """
    Count synonymous (S) and non-synonymous (N) sites for a given codon.
    Follows Nei-Gojobori (1986).
    """
    if table is None:
        table = get_codon_table()

    s_sites = 0.0
    n_sites = 0.0

    bases = ["T", "C", "A", "G"]

    # Translate original
    try:
        aa_orig = table.forward_table.get(codon)
        if aa_orig is None:  # Stop codon or invalid
            # If codon is stop codon, usually ignored in simple NG86
            # or treated specially.
            # We return 0,0 for stop codons to avoid skewing counts?
            return 0.0, 0.0
    except Exception:
        return 0.0, 0.0

    # For each position
    for pos in range(3):
        orig_base = codon[pos]
        changes = 0
        syn_changes = 0

        for base in bases:
            if base == orig_base:
                continue

            # Mutate
            mut_codon_list = list(codon)
            mut_codon_list[pos] = base
            mut_codon = "".join(mut_codon_list)

            if mut_codon in table.stop_codons:
                continue  # Ignore stop codon mutations pathway

            mut_aa = table.forward_table.get(mut_codon)
            changes += 1
            if mut_aa == aa_orig:
                syn_changes += 1

        if changes > 0:
            fract_syn = syn_changes / changes
            s_sites += fract_syn
            n_sites += 1 - fract_syn

    return s_sites, n_sites


def count_differences(codon1, codon2, table):
    """
    Count synonymous (Sd) and non-synonymous (Nd) differences
    between two codons.

    Mutational pathways through a stop codon are not counted. Returns None
    when the codons differ at two or three positions and every pathway passes
    through a stop codon (the pair cannot be counted).
    """
    if codon1 == codon2:
        return 0.0, 0.0

    # Check stop codons
    if codon1 in table.stop_codons or codon2 in table.stop_codons:
        return 0.0, 0.0

    # Unknown codons (lowercase, gaps, IUPAC codes) would translate to None
    # on both sides and be miscounted as synonymous.
    if codon1 not in table.forward_table or codon2 not in table.forward_table:
        return 0.0, 0.0

    aa1 = table.forward_table.get(codon1)
    aa2 = table.forward_table.get(codon2)

    diff_pos = [i for i in range(3) if codon1[i] != codon2[i]]
    num_diffs = len(diff_pos)

    sd, nd = 0.0, 0.0

    if num_diffs == 1:
        if aa1 == aa2:
            sd = 1.0
        else:
            nd = 1.0
    elif num_diffs == 2:
        # Two paths. Average them.
        paths = []
        # Path 1: Change pos1 first, then pos2
        mid1_list = list(codon1)
        mid1_list[diff_pos[0]] = codon2[diff_pos[0]]
        mid1 = "".join(mid1_list)

        # Path 2: Change pos2 first, then pos1
        mid2_list = list(codon1)
        mid2_list[diff_pos[1]] = codon2[diff_pos[1]]
        mid2 = "".join(mid2_list)

        for mid in [mid1, mid2]:
            if mid in table.stop_codons:
                continue  # Invalid path

            # Step 1
            s1, n1 = count_differences(codon1, mid, table)
            # Step 2
            s2, n2 = count_differences(mid, codon2, table)
            paths.append((s1 + s2, n1 + n2))

        if not paths:
            return None
        avg_s = sum(p[0] for p in paths) / len(paths)
        avg_n = sum(p[1] for p in paths) / len(paths)
        sd, nd = avg_s, avg_n

    elif num_diffs == 3:
        # 6 paths.
        paths = []
        for p in itertools.permutations(diff_pos):
            # p is order of changes, e.g. (0, 1, 2)
            current = list(codon1)
            step_sd, step_nd = 0.0, 0.0
            valid = True

            for idx in p:
                next_codon_list = list(current)
                next_codon_list[idx] = codon2[idx]
                next_codon = "".join(next_codon_list)

                if next_codon in table.stop_codons:
                    valid = False
                    break

                s, n = count_differences("".join(current), next_codon, table)
                step_sd += s
                step_nd += n
                current = next_codon_list

            if valid:
                paths.append((step_sd, step_nd))

        if not paths:
            return None
        avg_s = sum(p[0] for p in paths) / len(paths)
        avg_n = sum(p[1] for p in paths) / len(paths)
        sd, nd = avg_s, avg_n

    return sd, nd


@functools.lru_cache(maxsize=None)
def _site_counts(codon, genetic_code):
    """Cached ``count_site_types`` of one codon."""
    return count_site_types(codon, get_codon_table(genetic_code))


@functools.lru_cache(maxsize=None)
def _difference_counts(codon1, codon2, genetic_code):
    """Cached ``count_differences`` of one codon pair."""
    return count_differences(codon1, codon2, get_codon_table(genetic_code))


def calculate_pairwise_dnds(seq1, seq2, genetic_code=1):
    """
    Calculate dN/dS for two aligned coding sequences.

    Sequences are compared case-insensitively. Codon pairs are skipped (no
    sites, no differences) when either codon contains anything other than
    A/C/G/T (N, gaps, IUPAC codes), either codon is a stop codon, or every
    mutational pathway between them passes through a stop codon.

    Returns:
        tuple: (pN, pS, N_diff, S_diff, N_sites, S_sites), where pN and pS
        are uncorrected p-distances (N_diff / N_sites, S_diff / S_sites).
    """
    table = get_codon_table(genetic_code)
    seq1 = seq1.upper()
    seq2 = seq2.upper()

    if len(seq1) != len(seq2):
        raise ValueError("Sequences must be of equal length")

    if len(seq1) % 3 != 0:
        # Trailing partial codon is ignored (selection.py counts such genes)
        length = (len(seq1) // 3) * 3
        seq1 = seq1[:length]
        seq2 = seq2[:length]

    S_sites = 0.0
    N_sites = 0.0
    S_diff = 0.0
    N_diff = 0.0

    # Iterate codons
    for i in range(0, len(seq1), 3):
        codon1 = seq1[i : i + 3]
        codon2 = seq2[i : i + 3]

        if len(codon1) != 3 or len(codon2) != 3:
            continue
        if not (VALID_BASES.issuperset(codon1) and VALID_BASES.issuperset(codon2)):
            continue

        if codon1 not in table.forward_table or codon2 not in table.forward_table:
            continue  # stop codon in either sequence
        diff = _difference_counts(codon1, codon2, genetic_code)
        if diff is None:
            continue  # every pathway passes through a stop codon

        # Count Sites (Average of both)
        s1, n1 = _site_counts(codon1, genetic_code)
        s2, n2 = _site_counts(codon2, genetic_code)
        S_sites += (s1 + s2) / 2
        N_sites += (n1 + n2) / 2

        # Count Differences
        sd, nd = diff
        S_diff += sd
        N_diff += nd

    # Uncorrected p-distances; see jukes_cantor() for dN, dS
    pN = N_diff / N_sites if N_sites > 0 else 0.0
    pS = S_diff / S_sites if S_sites > 0 else 0.0

    return pN, pS, N_diff, S_diff, N_sites, S_sites


# Exact integer units: per-codon site counts are sums of k/1, k/2 or k/3 over
# three positions (multiples of 1/6), so the pair average (s1 + s2) / 2 is a
# multiple of 1/12. Differences average integer path sums over 1-6 valid
# pathways, so they are multiples of 1/lcm(1..6) = 1/60.
SITE_UNIT = 6
PAIR_SITE_UNIT = 2 * SITE_UNIT
DIFF_UNIT = 60


class RefTotals(NamedTuple):
    """
    Reference site counts of one coding sequence (see ``reference_totals``).

    Attributes:
        codons: Reference codons (uppercase; the trailing partial codon dropped).
        sites: Per codon (S, N) sites in units of 1/``SITE_UNIT``, or None for a
            codon that never counts (stop or not A/C/G/T in the reference).
        s_total, n_total: Gene totals of S and N sites when every codon equals
            the reference, in units of 1/``PAIR_SITE_UNIT``.
        genetic_code: NCBI genetic code id.
        s_terms, n_terms: Per codon float sites (0.0 if excluded), and
        s_prefix, n_prefix: their sequential running sums, for the
            ``exact=False`` mode of ``pairwise_counts_from_changes``.
    """

    codons: tuple
    sites: tuple
    s_total: int
    n_total: int
    genetic_code: int
    s_terms: np.ndarray
    n_terms: np.ndarray
    s_prefix: np.ndarray
    n_prefix: np.ndarray


@functools.lru_cache(maxsize=None)
def _site_units(codon, genetic_code):
    """(S, N) sites of a sense codon in units of 1/SITE_UNIT, None otherwise."""
    if not VALID_BASES.issuperset(codon):
        return None
    if codon not in get_codon_table(genetic_code).forward_table:
        return None  # stop codon
    s, n = _site_counts(codon, genetic_code)
    return round(s * SITE_UNIT), round(n * SITE_UNIT)


@functools.lru_cache(maxsize=None)
def _difference_units(codon1, codon2, genetic_code):
    """(Sd, Nd) of two sense codons in units of 1/DIFF_UNIT, None if uncountable."""
    diff = _difference_counts(codon1, codon2, genetic_code)
    if diff is None:
        return None
    return round(diff[0] * DIFF_UNIT), round(diff[1] * DIFF_UNIT)


def reference_totals(ref_seq, genetic_code=1):
    """
    Per-codon reference site counts and their gene totals, the part of
    ``calculate_pairwise_dnds`` shared by every sample compared with
    ``ref_seq``. Codons that are stop codons or contain anything other than
    A/C/G/T in the reference are excluded, as there.

    Returns:
        RefTotals.
    """
    ref_seq = ref_seq.upper()
    n_codons = len(ref_seq) // 3
    codons = tuple(ref_seq[3 * i : 3 * i + 3] for i in range(n_codons))
    sites = tuple(_site_units(c, genetic_code) for c in codons)
    s_total = sum(2 * x[0] for x in sites if x is not None)
    n_total = sum(2 * x[1] for x in sites if x is not None)
    floats = [_site_counts(c, genetic_code) if x is not None else (0.0, 0.0)
              for c, x in zip(codons, sites)]
    s_terms = np.array([f[0] for f in floats], dtype=float)
    n_terms = np.array([f[1] for f in floats], dtype=float)
    # np.cumsum adds strictly left to right, like calculate_pairwise_dnds
    return RefTotals(codons, sites, s_total, n_total, genetic_code,
                     s_terms, n_terms, np.cumsum(s_terms), np.cumsum(n_terms))


def _sequential_total(terms, prefix, new_terms):
    """
    Left-to-right float sum of ``terms`` with ``new_terms`` ({index: value})
    substituted: the prefix before the first substitution is reused.
    """
    if len(terms) == 0:
        return 0.0
    if not new_terms:
        return float(prefix[-1])
    i0 = min(new_terms)
    tail = terms[i0:].copy()
    for i, value in new_terms.items():
        tail[i - i0] = value
    start = prefix[i0 - 1] if i0 > 0 else 0.0
    return float(np.cumsum(np.concatenate(([start], tail)))[-1])


def pairwise_counts_from_changes(ref_codons, ref_totals, changed, exact=True):
    """
    ``calculate_pairwise_dnds(reference, sample)`` from only the codons where
    the sample differs from the reference.

    With ``exact=True`` counts are accumulated exactly in integers (sites in
    units of 1/12, differences in units of 1/60) and divided once at the end,
    so the result does not depend on codon order and every count is correctly
    rounded. With ``exact=False`` the float sums are formed in the same order
    as ``calculate_pairwise_dnds`` and are bit-for-bit identical to it (sites
    cost one vectorised running sum from the first changed codon).

    Args:
        ref_codons: Reference codons (``ref_totals.codons``).
        ref_totals: ``reference_totals`` of the reference.
        changed: {codon index: sample codon}. A codon with N (or any other
            non-A/C/G/T character) or a stop codon only removes the reference
            codon's sites; indices past the last complete codon are ignored.
        exact: Exact integer accumulation (True) or the legacy float order.

    Returns:
        tuple: (pN, pS, N_diff, S_diff, N_sites, S_sites), as
        ``calculate_pairwise_dnds``.
    """
    code = ref_totals.genetic_code
    sites = ref_totals.sites
    n_codons = len(ref_codons)
    s12, n12 = ref_totals.s_total, ref_totals.n_total
    sd60 = nd60 = 0
    new_s, new_n = {}, {}  # float site terms of changed codons (exact=False)
    sd_f = nd_f = 0.0
    for i in sorted(changed):
        if not 0 <= i < n_codons:
            continue
        ref_sites = sites[i]
        if ref_sites is None:
            continue  # never counted
        codon1 = ref_codons[i]
        codon2 = changed[i].upper()
        if codon2 == codon1:
            continue
        s12 -= 2 * ref_sites[0]
        n12 -= 2 * ref_sites[1]
        new_s[i] = new_n[i] = 0.0
        sample_sites = _site_units(codon2, code)
        if sample_sites is None:
            continue  # N, other non-ACGT, or stop codon in the sample
        diff = _difference_units(codon1, codon2, code)
        if diff is None:
            continue  # every pathway passes through a stop codon
        s12 += ref_sites[0] + sample_sites[0]
        n12 += ref_sites[1] + sample_sites[1]
        sd60 += diff[0]
        nd60 += diff[1]
        if not exact:
            s1, n1 = _site_counts(codon1, code)
            s2, n2 = _site_counts(codon2, code)
            new_s[i] = (s1 + s2) / 2
            new_n[i] = (n1 + n2) / 2
            sd, nd = _difference_counts(codon1, codon2, code)
            sd_f += sd
            nd_f += nd

    if exact:
        S_sites = s12 / PAIR_SITE_UNIT
        N_sites = n12 / PAIR_SITE_UNIT
        S_diff = sd60 / DIFF_UNIT
        N_diff = nd60 / DIFF_UNIT
    else:
        S_sites = _sequential_total(ref_totals.s_terms, ref_totals.s_prefix, new_s)
        N_sites = _sequential_total(ref_totals.n_terms, ref_totals.n_prefix, new_n)
        S_diff, N_diff = sd_f, nd_f
    pN = N_diff / N_sites if N_sites > 0 else 0.0
    pS = S_diff / S_sites if S_sites > 0 else 0.0
    return pN, pS, N_diff, S_diff, N_sites, S_sites


def jukes_cantor(p):
    """
    Jukes-Cantor (1969) correction of a p-distance, as used by Nei-Gojobori
    to turn pN, pS into dN, dS: d = -3/4 ln(1 - 4p/3).

    Args:
        p: Proportion of differing sites (scalar or array).

    Returns:
        Corrected distance; NaN where p >= 3/4 (saturated) or p is NaN.
    """
    p = np.asarray(p, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = -0.75 * np.log1p(-4.0 * p / 3.0)
    d = np.where(p < 0.75, d, np.nan)
    return float(d) if d.ndim == 0 else d


def dnds_ratio(dn, ds):
    """
    dN/dS: NaN if either value is NaN or both are 0; inf if dS is 0 and dN is
    positive; else dN / dS.

    Args:
        dn, ds: Scalars or arrays.

    Returns:
        float for scalar input, else an array.
    """
    dn = np.asarray(dn, dtype=float)
    ds = np.asarray(ds, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(ds > 0, dn / ds, np.where(dn > 0, np.inf, np.nan))
    r = np.where(np.isnan(dn) | np.isnan(ds), np.nan, r)
    return float(r) if r.ndim == 0 else r
