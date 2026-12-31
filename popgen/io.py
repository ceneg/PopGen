"""Input and output: VCF and metadata reading, output paths, file names and
atomic writes."""

import gzip
import logging
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Iterator

import allel
import numpy as np
import pandas as pd

from popgen.runlog import check_memory, die

log = logging.getLogger(__name__)

# Peak memory of read_vcf + downstream arrays, as a multiple of the VCF size
VCF_MEMORY_FACTOR = 1.0
# Assumed compression ratio of a .vcf.gz / .vcf.bgz, for the memory estimate
GZIP_RATIO = 10


def ensure_biallelic(callset: dict) -> None:
    """Exit with an error if the callset has multi-allelic sites."""
    if "variants/numalt" in callset:
        numalt = callset["variants/numalt"]
        multiallelic_count = np.sum(numalt > 1)
        if multiallelic_count > 0:
            die(f"Found {multiallelic_count} multiallelic sites in VCF. "
                "Please provide a strictly biallelic VCF.")


def ensure_unique_positions(callset: dict) -> None:
    """
    Exit if two records share CHROM and POS: a multi-allelic site split into
    biallelic records (e.g. ``bcftools norm -m-``), or a duplicated record.
    Such a site would be counted as several sites, and the split records code
    the other ALT alleles as REF or missing.
    """
    if "variants/CHROM" not in callset or "variants/POS" not in callset:
        return
    sites = pd.DataFrame({"chrom": np.asarray(callset["variants/CHROM"]),
                          "pos": np.asarray(callset["variants/POS"])})
    dup = sites[sites.duplicated()].drop_duplicates()
    if len(dup):
        names = [f"{c}:{p}" for c, p in zip(dup["chrom"], dup["pos"])]
        die(f"{len(dup)} positions have more than one SNP record ({_first(names)}): "
            "multi-allelic sites split into biallelic records (e.g. by bcftools "
            "norm -m-) or duplicated records. Join split sites with bcftools "
            "norm -m+ and keep biallelic SNPs only (bcftools view -m2 -M2 -v snps), "
            "or remove the duplicates.")


def drop_non_snps(callset: dict) -> dict:
    """
    Keep only SNP records: drop indels, MNPs, ``*`` and symbolic alleles and
    records with no ALT (``ALT = .``), using scikit-allel's ``variants/is_snp``.

    Multi-allelic SNPs are kept, so that ``ensure_biallelic`` still refuses
    them; a multi-allelic indel is dropped. Every ``variants/*`` and
    ``calldata/*`` array is filtered along its first (variant) axis. Arrays
    are copied only when a record is dropped; a clean callset is returned
    unchanged (the same dict and arrays). Logs one warning with the counts.

    Args:
        callset: scikit-allel callset with ``variants/is_snp`` and
            ``variants/numalt``; without them it is returned unchanged.

    Returns:
        dict: The filtered callset.
    """
    if "variants/is_snp" not in callset or "variants/numalt" not in callset:
        return callset
    keep = np.asarray(callset["variants/is_snp"], dtype=bool)
    if keep.all():
        return callset
    n_variants = keep.shape[0]
    no_alt = np.asarray(callset["variants/numalt"]) == 0
    n_no_alt = int(np.sum(no_alt & ~keep))
    n_non_snp = int(np.sum(~keep)) - n_no_alt
    filtered = _subset_records(callset, keep)
    log.warning(f"Warning: dropped {_records(n_non_snp, 'non-SNP ')} "
                f"(indels/MNPs/*) and {_records(n_no_alt)} with no ALT; "
                f"{int(keep.sum())} of {_records(n_variants)} kept.")
    return filtered


def _subset_records(callset: dict, keep: np.ndarray) -> dict:
    """
    A new callset with every ``variants/*`` and ``calldata/*`` array filtered
    along its first (variant) axis by the boolean mask ``keep``.
    """
    n_variants = keep.shape[0]
    filtered = {}
    for key, value in callset.items():
        if (key.startswith(("variants/", "calldata/"))
                and getattr(value, "ndim", 0) >= 1
                and value.shape[0] == n_variants):
            value = value[keep]
        filtered[key] = value
    return filtered


def read_filter_column(vcf_file: str | Path) -> np.ndarray:
    """
    The raw FILTER value (column 7) of every data record, in file order, as
    an array of ``str``.

    scikit-allel cannot be used for this: it reports ``FILTER = .`` and a
    failed filter alike (``variants/FILTER_PASS`` False), and has a
    ``variants/FILTER_<name>`` field only for filters declared in a
    ``##FILTER`` header line. The file is streamed (plain or gzip/BGZF), only
    the first seven fields of each line are split, and lines that are blank
    are skipped, as scikit-allel skips them. A data line with fewer than the
    eight fixed VCF fields is an error (it is truncated, not filtered).
    """
    with open(vcf_file, "rb") as f:
        gzipped = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if gzipped else open
    values = []
    with opener(vcf_file, "rb") as f:
        for line_no, line in enumerate(f, 1):
            if line.startswith(b"#") or not line.strip():
                continue
            fields = line.split(b"\t", 7)
            if len(fields) < 8:
                die(f"{vcf_file}: data line {line_no} has {len(fields)} "
                    "tab-separated fields, expected at least 8 (truncated "
                    "record?).")
            values.append(fields[6].strip().decode())
    return np.array(values, dtype=str)


def drop_filtered(callset: dict, filters: np.ndarray, keep_filtered: bool = False,
                  ) -> dict:
    """
    Keep only records whose FILTER is ``PASS`` or ``.`` (no filter applied);
    records that failed a filter (e.g. ``LowQual``, ``q10;LowQual``) are
    dropped with one warning that counts them by FILTER value.

    Args:
        callset: scikit-allel callset (all records of the VCF, in file order).
        filters: Raw FILTER values from ``read_filter_column``, one per record.
        keep_filtered: Keep every record (only log how many failed a filter).

    Returns:
        dict: The filtered callset; the same dict if nothing is dropped.
    """
    keep = np.isin(filters, ["PASS", "."])
    n_failed = int(np.sum(~keep))
    if n_failed == 0:
        return callset
    counts = Counter(filters[~keep].tolist())
    top = ", ".join(f"{name}: {n}" for name, n in counts.most_common(5))
    more = ", ..." if len(counts) > 5 else ""
    if keep_filtered:
        log.warning(f"Warning: keeping {_records(n_failed)} that failed a VCF "
                    f"FILTER ({top}{more}), as --keep-filtered was given.")
        return callset
    log.warning(f"Warning: dropped {_records(n_failed)} that failed a VCF FILTER "
                f"({top}{more}); {int(keep.sum())} of {_records(len(keep))} with "
                "FILTER PASS or '.' kept (use --keep-filtered to keep them all).")
    return _subset_records(callset, keep)


def _n_records(callset: dict) -> int:
    """Number of records in a callset (0 if no ``variants/*`` field was read)."""
    return next((len(v) for k, v in callset.items() if k.startswith("variants/")), 0)


def _records(n: int, kind: str = "") -> str:
    """``"1 record"`` or ``"N records"``, with ``kind`` before the noun."""
    return f"{n} {kind}record{'' if n == 1 else 's'}"


def read_vcf(vcf_file: str | Path, fields="*", require_gt: bool = True,
             keep_filtered: bool = False) -> tuple:
    """
    Read a VCF with scikit-allel; exit on unreadable or multi-allelic input.
    Records whose FILTER is neither ``PASS`` nor ``.`` are dropped with one
    warning (``drop_filtered``), unless ``keep_filtered``; then non-SNP
    records (indels, MNPs, ``*`` alleles, ``ALT = .``) are dropped with one
    warning (``drop_non_snps``).

    Args:
        vcf_file: VCF path (plain or gzip-compressed).
        fields: scikit-allel fields to load (``variants/numalt``,
            ``variants/is_snp``, ``variants/CHROM`` and ``variants/POS`` are
            added so that multi-allelic, split multi-allelic and non-SNP
            sites are always detected).
        require_gt: Exit if the VCF has no samples, or if genotypes were
            requested (``calldata/GT``) and the VCF has none.
        keep_filtered: Keep records that failed a FILTER (the
            ``--keep-filtered`` option of the scripts).

    Returns:
        tuple: (samples, ``allel.GenotypeArray`` or None, callset dict).
    """
    log.info(f"Reading VCF file {vcf_file}...")
    vcf_file = str(vcf_file)
    # Read numalt, is_snp, CHROM and POS whenever variants are loaded, so every
    # script refuses multi-allelic input (also split into records at one
    # position) and analyses SNPs only (a samples-only read
    # stays a header-only read)
    if fields != "*":
        fields = list(fields)
        if any(f != "samples" for f in fields):
            for f in ("variants/numalt", "variants/is_snp", "variants/CHROM",
                      "variants/POS"):
                if f not in fields:
                    fields.append(f)
    path = Path(vcf_file)
    if fields != ["samples"] and path.exists():
        ratio = GZIP_RATIO if path.name.endswith((".gz", ".bgz")) else 1
        check_memory(VCF_MEMORY_FACTOR * ratio * path.stat().st_size,
                     f"Reading {vcf_file}")
    try:
        callset = allel.read_vcf(vcf_file, fields=fields)
    except Exception as e:
        die(f"could not read VCF: {e}")

    if callset is None:
        die("VCF file seems empty or invalid.")
    # scikit-allel reads an unparsable POS (e.g. 'XX') as 0, with only a
    # warning; VCF positions are 1-based
    if "variants/POS" in callset:
        bad = np.flatnonzero(np.asarray(callset["variants/POS"]) < 1)
        if len(bad):
            chrom = callset.get("variants/CHROM")
            where = [f"{chrom[i]} record {i + 1}" if chrom is not None
                     else f"record {i + 1}" for i in bad]
            die(f"{vcf_file} has {_records(len(bad))} with a non-positive or "
                f"unparsable POS: {_first(where)}.")

    # FILTER first, so the later counts and checks see only the records used
    # (a failed duplicate of a PASS record is no duplicate)
    n_records = _n_records(callset)
    if n_records:
        filters = read_filter_column(vcf_file)
        if len(filters) != n_records:
            die(f"could not read the FILTER column of {vcf_file}: "
                f"{len(filters)} values for {_records(n_records)}.")
        callset = drop_filtered(callset, filters, keep_filtered)
        if not _n_records(callset):
            die(f"{vcf_file} has no record with FILTER PASS or '.' "
                f"({_records(n_records)} read); use --keep-filtered to analyse "
                "them anyway.")
    # SNP filter next: a multi-allelic indel is dropped, a multi-allelic SNP
    # still exits
    n_records = len(callset.get("variants/is_snp", []))
    callset = drop_non_snps(callset)
    if n_records and not len(callset["variants/is_snp"]):
        die(f"{vcf_file} has no SNP records ({_records(n_records)} read, all "
            "indels, MNPs, '*' or symbolic alleles, or with no ALT).")
    if "variants/numalt" in callset:
        ensure_biallelic(callset)
    # After the SNP filter: an indel at the position of a SNP is no duplicate
    ensure_unique_positions(callset)

    samples = callset.get("samples", [])
    names = [str(x) for x in samples]
    dup = [x for x in dict.fromkeys(names) if names.count(x) > 1]
    if dup:
        die(f"{vcf_file} has duplicate sample names: {_first(dup)}.")
    gt = callset.get("calldata/GT")
    gt = allel.GenotypeArray(gt) if gt is not None else None

    if require_gt:
        if len(samples) == 0:
            die(f"{vcf_file} has no sample columns.")
        if gt is None and (fields == "*" or "calldata/GT" in fields):
            die(f"{vcf_file} has no genotypes (FORMAT field GT).")

    if gt is not None:
        log.info(f"Loaded {len(samples)} samples and {gt.shape[0]} variants.")
    else:
        log.info(f"Loaded {len(samples)} samples.")

    return samples, gt, callset


def _first(names, n: int = 5) -> str:
    """The first ``n`` names, comma-separated, with "..." if there are more."""
    names = [str(x) for x in names]
    return ", ".join(names[:n]) + (", ..." if len(names) > n else "")


def load_metadata(meta_path: str | Path, samples) -> pd.DataFrame:
    """
    Load the tab-separated metadata, one row per VCF sample.

    Every value is read as a string (sample ``007`` stays ``007``, a year stays
    ``"2019"``). Exits if the file cannot be read, has no ``strain`` column,
    has empty or duplicated strains, or names none of the VCF samples.

    Args:
        meta_path: Metadata file with a ``strain`` column.
        samples: VCF sample names, in VCF order.

    Returns:
        DataFrame indexed by ``strain``, exactly one row per sample in sample
        order; samples without metadata (one warning) have all-NaN rows.
        A file with only the ``strain`` column gives zero columns.
    """
    log.info(f"Loading metadata from {meta_path}...")
    try:
        meta = pd.read_csv(meta_path, sep="\t", dtype=str)
    except Exception as e:
        die(f"could not read metadata {meta_path}: {e}")
    meta.columns = [str(c).strip() for c in meta.columns]
    dup = meta.columns[meta.columns.duplicated()].unique()
    if len(dup):
        die(f"Metadata {meta_path} has duplicate column names: {_first(dup)}.")

    if "strain" not in meta.columns:
        die("Metadata must have 'strain' column.")

    strain = meta["strain"].str.strip()
    if strain.isna().any() or (strain == "").any():
        die(f"Metadata {meta_path} has rows with an empty 'strain' value.")
    dup = strain[strain.duplicated()].unique()
    if len(dup):
        die(f"Metadata {meta_path} lists {len(dup)} strains more than once: "
            f"{_first(dup)}.")
    meta = meta.assign(strain=strain).set_index("strain")

    samples = [str(s) for s in samples]
    missing = [s for s in samples if s not in meta.index]
    if len(missing) == len(samples):
        die(f"None of the VCF samples is in the metadata {meta_path}. "
            f"VCF samples: {_first(samples)}; metadata strains: "
            f"{_first(meta.index)}.")
    if missing:
        log.warning(f"Warning: {len(missing)} samples missing from metadata "
                    f"({_first(missing)}); their metadata values are empty.")

    meta = meta.reindex(samples)
    meta.index.name = "strain"
    return meta


@dataclass(frozen=True)
class OutputPaths:
    """Output files of a prefix ``DIR/NAME``: ``DIR/results/NAME.*``."""

    results: Path
    name: str

    def table(self, suffix: str) -> Path:
        """``DIR/results/NAME.<suffix>`` (tables, Newick, logs)."""
        return self.results / f"{self.name}.{suffix}"

    def png(self, stem: str) -> Path:
        """``DIR/results/png/NAME.<stem>.png``."""
        return self.results / "png" / f"{self.name}.{stem}.png"

    def svg(self, stem: str) -> Path:
        """``DIR/results/svg/NAME.<stem>.svg``."""
        return self.results / "svg" / f"{self.name}.{stem}.svg"


def ensure_output_dirs(out_prefix: str | Path) -> OutputPaths:
    """
    Create ``DIR/results``, ``DIR/results/png`` and ``DIR/results/svg`` for an
    output prefix ``DIR/NAME``.

    Returns:
        OutputPaths: The output file names of the prefix.
    """
    raw = str(out_prefix)
    if raw.endswith("/") or Path(raw).name in ("", ".", ".."):
        die(f"--out must be a file prefix DIR/NAME, got '{raw}'.")
    out_path = Path(out_prefix).absolute()
    paths = OutputPaths(out_path.parent / "results", out_path.name)
    for d in (paths.results, paths.results / "png", paths.results / "svg"):
        d.mkdir(parents=True, exist_ok=True)
    return paths


def safe_name(text) -> str:
    """
    ``text`` made safe as a file-name component: runs of characters other than
    letters, digits, ``_``, ``.`` and ``-`` become ``_`` (``dN/dS`` -> ``dN_dS``).
    """
    s = re.sub(r"[^\w.-]+", "_", str(text)).strip("_")
    return s if s.strip(".") else "_"  # never "", "." or ".."


def safe_names(names) -> dict:
    """
    {name: ``safe_name(name)``}; exits if two names give the same file name.
    """
    safe = {}
    for name in names:
        s = safe_name(name)
        clash = [n for n, t in safe.items() if t == s]
        if clash:
            die(f"'{clash[0]}' and '{name}' give the same file name '{s}'; "
                "rename one of them.")
        safe[name] = s
    return safe


@contextmanager
def atomic_write(path: str | Path, mode: str = "w") -> Iterator[IO]:
    """
    Open ``path.tmp`` for writing and rename it to ``path`` when the block ends
    without an error (a killed run leaves no truncated file under ``path``).
    On an error the temporary file is removed and ``path`` is untouched.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, mode) as f:
            yield f
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_table(df, path: str | Path, **to_csv_kwargs) -> None:
    """``df.to_csv(path, **to_csv_kwargs)``, written atomically."""
    with atomic_write(path) as f:
        df.to_csv(f, **to_csv_kwargs)
