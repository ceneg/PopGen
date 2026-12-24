import numpy as np
import pytest


@pytest.fixture(scope="module")
def net(load_script):
    return load_script("network")


def collapse(net, names, g, threshold):
    """Matrix-based collapse as in network.main: (cluster_map, groups, dist)."""
    from scipy.spatial.distance import squareform

    from popgen.genotypes import distance_matrices

    diff_square = squareform(distance_matrices(g)[1])
    cluster_map, reps = net.collapse_sequences(names, diff_square, threshold)
    groups = [f"G{i + 1}" for i in range(len(reps))]
    return cluster_map, groups, diff_square[np.ix_(reps, reps)]


def test_collapse_ignores_missing(net):
    g = np.array([[0, 1, 0], [0, -1, 0], [1, 0, 1]])
    cluster_map, names, dist = collapse(net, ["a", "b", "c"], g, 0)
    assert cluster_map == {"a": "G1", "b": "G1", "c": "G2"}
    assert names == ["G1", "G2"]
    assert dist[0, 1] == 3


def groups_of(cluster_map):
    """Partition as a set of frozensets of sample names."""
    members = {}
    for sample, gid in cluster_map.items():
        members.setdefault(gid, set()).add(sample)
    return {frozenset(m) for m in members.values()}


def collapse_all_orders(net, names, diff_square, threshold):
    """collapse_sequences on every input order: {(cluster_map, rep names)}."""
    from itertools import permutations

    results = set()
    for perm in permutations(range(len(names))):
        p_names = [names[i] for i in perm]
        p_diff = diff_square[np.ix_(perm, perm)]
        cluster_map, reps = net.collapse_sequences(p_names, p_diff, threshold)
        results.add((tuple(sorted(cluster_map.items())),
                     tuple(p_names[r] for r in reps)))
    return results


def test_collapse_triangle_independent_of_order(net):
    """d(A,B) = d(B,C) = 1, d(A,C) = 2: greedy gave {A,B},{C} or {A,B,C}."""
    names = ["A", "B", "C"]
    diff_square = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    results = collapse_all_orders(net, names, diff_square, 1)
    assert len(results) == 1
    (cluster_map, reps), = results
    cluster_map = dict(cluster_map)
    assert groups_of(cluster_map) == {frozenset("AB"), frozenset("C")}
    assert cluster_map == {"A": "G1", "B": "G1", "C": "G2"}
    assert reps == ("A", "C")
    # complete linkage: no group spans more than the threshold
    for group in groups_of(cluster_map):
        idx = [names.index(s) for s in group]
        assert diff_square[np.ix_(idx, idx)].max() <= 1


def test_collapse_missing_data_independent_of_order(net):
    """A = (0, .), B = (0, 1), C = (0, 0): A is 0 from both B and C."""
    from scipy.spatial.distance import squareform

    from popgen.genotypes import distance_matrices

    names = ["A", "B", "C"]
    g = np.array([[0, -1], [0, 1], [0, 0]])
    diff_square = squareform(distance_matrices(g)[1])
    assert diff_square.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 0]]
    results = collapse_all_orders(net, names, diff_square, 0)
    assert len(results) == 1
    (cluster_map, _), = results
    groups = groups_of(dict(cluster_map))
    assert len(groups) == 2 and frozenset("BC") not in groups
    assert groups in ({frozenset("AB"), frozenset("C")},
                      {frozenset("AC"), frozenset("B")})


def test_collapse_edge_cases(net):
    assert net.collapse_sequences([], np.zeros((0, 0)), 0) == ({}, [])
    assert net.collapse_sequences(["x"], np.zeros((1, 1)), 0) == ({"x": "G1"}, [0])
    cluster_map, reps = net.collapse_sequences(["b", "a", "c"], np.zeros((3, 3)), 0)
    assert cluster_map == {"a": "G1", "b": "G1", "c": "G1"} and reps == [1]


def test_collapse_numbers_groups_in_natural_name_order(net):
    names = ["S10", "S2", "S1"]
    diff_square = np.array([[0, 5, 5], [5, 0, 5], [5, 5, 0]], dtype=float)
    cluster_map, reps = net.collapse_sequences(names, diff_square, 0)
    assert cluster_map == {"S1": "G1", "S2": "G2", "S10": "G3"}
    assert [names[r] for r in reps] == ["S1", "S2", "S10"]


def test_layout_draws_short_edges_shorter(net):
    import networkx as nx

    G = nx.Graph()
    G.add_edge("a", "b", weight=100)
    G.add_edge("b", "c", weight=1)
    pos = net.layout_tree(G)
    assert np.linalg.norm(pos["b"] - pos["c"]) < np.linalg.norm(pos["a"] - pos["b"])


def test_msn_is_minimum_spanning_tree(net):
    from scipy.sparse.csgraph import minimum_spanning_tree

    rng = np.random.default_rng(0)
    g = rng.integers(0, 2, (9, 60))
    _, names, dist = collapse(net, [str(i) for i in range(9)], g, 0)
    tree = net.build_msn(names, dist)
    assert tree.number_of_edges() == len(names) - 1
    total = sum(d["weight"] for _, _, d in tree.edges(data=True))
    assert total == minimum_spanning_tree(dist).sum()


GOLDEN = __import__("conftest").PROJECT_ROOT / "tests" / "golden"


def near_identical_genotypes():
    """12 samples x 80 sites: 3 haplotypes with 0-4 private flips, 10% missing."""
    rng = np.random.default_rng(11)
    bases = rng.integers(0, 2, (3, 80))
    g = bases[np.arange(12) % 3].copy()
    for i in range(12):
        flips = rng.choice(80, rng.integers(0, 5), replace=False)
        g[i, flips] = 1 - g[i, flips]
    g[rng.random(g.shape) < 0.1] = -1
    return [f"s{i}" for i in range(12)], g


def test_collapse_matches_v101_record(net):
    """
    T-NET-1 (R6): collapse and representative distances as recorded from v1.01,
    regenerated for complete linkage: at threshold 0 v1.01 grouped s0, s3 and
    s6 although s3 and s6 differ at one site (both are 0 from s0 only through
    missing calls); thresholds 2 and 5 are unchanged.
    """
    import json
    import os

    names, g = near_identical_genotypes()
    got = {}
    for threshold in (0, 2, 5):
        cluster_map, gnames, dist = collapse(net, names, g, threshold)
        got[str(threshold)] = {"cluster_map": cluster_map, "groups": gnames,
                               "dist": dist.tolist()}
    record = GOLDEN / "net_collapse.json"
    if os.environ.get("POPGEN_UPDATE_GOLDEN") == "1":
        record.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    assert got == json.loads(record.read_text())
    assert len(got["0"]["groups"]) > len(got["5"]["groups"])  # threshold matters


def test_one_genotype_without_metadata(tmp_path):
    from conftest import run_script

    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tb\tc\n"
    )
    vcf = tmp_path / "same.vcf"
    vcf.write_text(header + "c1\t5\t.\tA\tC\t.\tPASS\t.\tGT\t1\t1\t1\n"
                   + "c1\t9\t.\tG\tT\t.\tPASS\t.\tGT\t0\t0\t0\n")
    result = run_script("network", tmp_path, "--vcf", vcf, "--out", tmp_path / "net")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "results" / "png" / "net.group.msn.png").stat().st_size > 0
    summary = (tmp_path / "results" / "net.genotype_summary.txt").read_text()
    assert summary == "#G1\na\nb\nc\n\n"


def test_failed_sample_exits(tmp_path):
    """T-NET-2 (B8): an all-missing sample no longer joins G1."""
    from conftest import example_vcf_failed_sample, run_script

    vcf = example_vcf_failed_sample(tmp_path / "failed.vcf", "S05")
    result = run_script("network", tmp_path, "--vcf", vcf, "--out", tmp_path / "net")
    assert result.returncode != 0
    assert "S05" in result.stdout + result.stderr
    assert not (tmp_path / "results" / "net.genotype_summary.txt").exists()


def test_bad_metadata_exits_before_output(tmp_path):
    """B11: metadata is validated before any work or output."""
    from conftest import PROJECT_ROOT, run_script

    vcf = PROJECT_ROOT / "examples" / "data" / "example.vcf"
    meta = tmp_path / "m.tsv"
    meta.write_text("strain\ta/b\ta b\nS01\tx\ty\n")
    result = run_script("network", tmp_path, "--vcf", vcf, "--meta", meta,
                        "--out", tmp_path / "net")
    assert result.returncode == 1, result.stdout + result.stderr
    assert not [p for p in (tmp_path / "results").rglob("*") if p.is_file()]


def test_scale_missing_restores_proportional_distance(net):
    """A sample called at half the sites: raw differences halve, scaled do not."""
    from popgen.genotypes import distance_matrices

    n_sites = 100
    ref = np.zeros(n_sites, dtype=int)
    full = ref.copy()
    full[:20] = 1  # 20 differences from ref, all called
    half = full.copy()
    half[1::2] = -1  # same haplotype, 50% missing
    g = np.vstack([ref, full, half])
    _, diffs, compared = distance_matrices(g)
    # condensed order: (ref, full), (ref, half), (full, half)
    assert diffs.tolist() == [20, 10, 0]
    scaled = net.scale_missing_differences(diffs, compared, n_sites)
    np.testing.assert_allclose(scaled, [20, 20, 0])
    np.testing.assert_allclose(scaled / n_sites, diffs / compared)  # proportions


def two_sample_vcf(path):
    """a: all REF; c: ALT at 4 of 20 sites, but missing at 10 (2 ALT seen)."""
    header = (
        "##fileformat=VCFv4.2\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ta\tc\n"
    )
    c = ["1"] * 4 + ["0"] * 16
    for i in (2, 3, *range(10, 18)):
        c[i] = "."
    body = "".join(f"c1\t{10 * (i + 1)}\t.\tA\tC\t.\tPASS\t.\tGT\t0\t{c[i]}\n"
                   for i in range(20))
    path.write_text(header + body)
    return path


@pytest.mark.parametrize("scale, expected", [
    (False, "#G1\na\nc\n\n"),  # 2 raw differences <= --contract 2
    (True, "#G1\na\n\n#G2\nc\n\n"),  # 2 x 20 / 10 = 4 scaled differences
])
def test_scale_missing_flag_changes_collapsing(tmp_path, scale, expected):
    from conftest import run_script

    vcf = two_sample_vcf(tmp_path / "miss.vcf")
    args = ["--vcf", vcf, "--contract", "2", "--out", tmp_path / "net"]
    result = run_script("network", tmp_path, *args, *(["--scale-missing"] * scale))
    assert result.returncode == 0, result.stdout + result.stderr
    summary = (tmp_path / "results" / "net.genotype_summary.txt").read_text()
    assert summary == expected
