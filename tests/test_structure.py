import numpy as np
import pytest
from Bio import Phylo

from scipy.spatial.distance import squareform

from popgen.genotypes import distance_matrices
from popgen.io import ensure_output_dirs


@pytest.fixture(scope="module")
def st(load_script):
    return load_script("structure")


def test_ellipse_scale_is_95_percent(st):
    assert st.ELLIPSE_N_STD == pytest.approx(2.4477, abs=1e-4)


def test_impute_missing_uses_column_mean(st):
    x = st.impute_missing(np.array([[0, -1], [1, 1], [1, 0]]))
    np.testing.assert_allclose(x, [[0, 0.5], [1, 1], [1, 0]])


def test_newick_patristic_distance_equals_upgma(st, tmp_path):
    g = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1]])
    dist = squareform(distance_matrices(g)[0])
    st.plot_tree(dist, ["a", "b", "c"], ensure_output_dirs(tmp_path / "t"))
    tree = Phylo.read(str(tmp_path / "results" / "t.upgma.nwk"), "newick")
    assert tree.distance("a", "b") == pytest.approx(dist[0, 1])


def test_dapc_n_pcs_skips_low_variance_pcs(st):
    evr = np.array([0.55, 0.31, 0.08, 0.03, 0.01, 0.0])
    assert st.dapc_n_pcs(evr, 92) == 3
    assert st.dapc_n_pcs(np.array([0.99, 0.01]), 92) == 2  # at least 2


def test_choose_dapc_clusters_avoids_tiny_clusters(st):
    rng = np.random.default_rng(1)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    coords = np.vstack([c + rng.normal(0, 0.5, (10, 2)) for c in centres])
    labels, k = st.choose_dapc_clusters(coords)
    assert k >= 3
    assert np.bincount(labels).min() >= st.DAPC_MIN_CLUSTER
    # a lone outlier: no k qualifies, the smallest k (2; 3 in 1.11) is used
    labels, k = st.choose_dapc_clusters(np.vstack([coords[:20], [[30, 30]]]))
    assert k == 2


def ultrametric(scale):
    """Distances of ((0,1),2) and (3,4): an ultrametric that UPGMA reproduces."""
    d = np.full((5, 5), 0.8)
    d[0, 1] = d[1, 0] = 0.2
    d[[0, 1], 2] = d[2, [0, 1]] = 0.4
    d[3, 4] = d[4, 3] = 0.3
    np.fill_diagonal(d, 0)
    return d * scale


def read_back(st, tmp_path, dist, names):
    st.plot_tree(dist, names, ensure_output_dirs(tmp_path / "t"))
    return Phylo.read(str(tmp_path / "results" / "t.upgma.nwk"), "newick")


def test_newick_quotes_special_names(st, tmp_path):
    """T-STR-1 (B9)."""
    names = ["a b", "c(1)", "d:x", "e'f", "g_h"]
    dist = ultrametric(1.0)
    tree = read_back(st, tmp_path, dist, names)
    assert sorted(t.name for t in tree.get_terminals()) == sorted(names)
    for i in range(5):
        for j in range(i + 1, 5):
            assert tree.distance(names[i], names[j]) == pytest.approx(dist[i, j])


def test_newick_keeps_short_branches(st, tmp_path):
    """T-STR-2 (B9)."""
    names = list("abcde")
    dist = ultrametric(3e-7 / 0.8)  # distances 7.5e-8 .. 3e-7
    tree = read_back(st, tmp_path, dist, names)
    for i in range(5):
        for j in range(i + 1, 5):
            got = tree.distance(names[i], names[j])
            assert got > 0 and abs(got - dist[i, j]) < 1e-12


def test_choose_dapc_clusters_needs_four_distinct(st):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    coords = np.repeat(points, 4, axis=0)  # 12 rows, 3 distinct
    assert st.choose_dapc_clusters(coords) == (None, 0)


def test_three_samples_still_write_the_tree(tmp_path):
    """T-STR-3 (B10)."""
    from conftest import PROJECT_ROOT, example_vcf_subset, run_script

    vcf = example_vcf_subset(tmp_path / "three.vcf", 3)
    meta = PROJECT_ROOT / "examples" / "data" / "metadata.tsv"
    result = run_script("structure", tmp_path, "--vcf", vcf, "--meta", meta,
                        "--out", tmp_path / "ex")
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "results" / "ex.upgma.nwk").exists()
    assert not (tmp_path / "results" / "ex.dapc.tsv").exists()
    log_text = next((tmp_path / "logs").iterdir()).read_text()
    assert any("WARNING" in line and "DAPC" in line for line in log_text.splitlines())


def test_metadata_column_with_slash(tmp_path):
    from conftest import PROJECT_ROOT, run_script

    data = PROJECT_ROOT / "examples" / "data"
    meta = tmp_path / "meta.tsv"
    meta.write_text((data / "metadata.tsv").read_text()
                    .replace("habitat", "host/substrate", 1))
    result = run_script("structure", tmp_path, "--vcf", data / "example.vcf",
                        "--meta", meta, "--out", tmp_path / "ex")
    assert result.returncode == 0, result.stdout + result.stderr
    png = tmp_path / "results" / "png" / "ex.pca.host_substrate.annotated.png"
    assert png.exists()


def test_failed_sample_exits_before_output(tmp_path):
    """T-STR-5 (B8)."""
    from conftest import PROJECT_ROOT, example_vcf_failed_sample, run_script

    vcf = example_vcf_failed_sample(tmp_path / "failed.vcf", "S05")
    meta = PROJECT_ROOT / "examples" / "data" / "metadata.tsv"
    result = run_script("structure", tmp_path, "--vcf", vcf, "--meta", meta,
                        "--out", tmp_path / "ex")
    assert result.returncode != 0
    assert "S05" in result.stdout + result.stderr
    assert not [p for p in (tmp_path / "results").rglob("*") if p.is_file()]


def test_newick_label(st):
    assert st.newick_label("S01") == "S01"
    assert st.newick_label("g_h") == "g_h"
    assert st.newick_label("a b") == "'a b'"
    assert st.newick_label("e'f") == "'e''f'"


def test_newick_deep_ladder_tree(st, tmp_path):
    """B9: an explicit stack, so a 1200-tip ladder does not hit the recursion limit."""
    n = 1200
    x = np.cumsum(np.arange(n, dtype=float))  # each tip joins the growing cluster
    dist = np.abs(x[:, None] - x[None, :])
    names = [f"s{i}" for i in range(n)]
    tree = read_back(st, tmp_path, dist, names)
    assert tree.count_terminals() == n


def test_coordinate_named_metadata_column(st, tmp_path):
    """B21 k: a metadata column named PC1 does not replace the coordinates."""
    import pandas as pd

    df = pd.DataFrame({"PC1": [0.0, 1.0, 2.0], "PC2": [0.0, 1.0, 0.0]},
                      index=["a", "b", "c"])
    meta = pd.DataFrame({"PC1": ["x", "y", None]},
                        index=pd.Index(["a", "b", "c"], name="strain"))
    st.plot_by_metadata(df, "PC1", "PC2", meta, ensure_output_dirs(tmp_path / "t"),
                        "pca", "PCA")
    assert df["PC1"].tolist() == [0.0, 1.0, 2.0]
    assert (tmp_path / "results" / "png" / "t.pca.PC1.annotated.png").exists()


def test_ellipse_of_collinear_group_is_finite(st):
    import matplotlib.pyplot as plt

    x, y = np.array([0.3, 0.3, 1.7]), np.array([-1.1, -1.1, 2.9])
    fig, ax = plt.subplots()
    st.add_confidence_ellipse(ax, x, y)
    ell = ax.patches[0]
    assert np.isfinite(ell.width) and np.isfinite(ell.height)
    plt.close(fig)


def test_dapc_on_clonal_clusters_warns_instead_of_crashing(st, tmp_path, caplog):
    """ADR-6/B10: an LDA failure skips DAPC; it never stops the run."""
    import pandas as pd
    from sklearn.decomposition import PCA

    x = np.repeat(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float),
                  3, axis=0)
    pca = PCA(random_state=42).fit(x)
    samples = [f"s{i}" for i in range(len(x))]
    meta = pd.DataFrame(index=pd.Index(samples, name="strain"))
    paths = ensure_output_dirs(tmp_path / "st")
    assert st.run_dapc(pca, pca.transform(x), samples, meta, paths) is None
    assert "DAPC skipped" in caplog.text


def simulated_genotypes(sizes, n_sites=2000, fst=0.2, seed=0):
    """
    Haploid 0/1 genotypes of populations of the given sizes, with allele
    frequencies drawn from the Balding-Nichols model around shared ancestral
    frequencies (divergence ``fst``).
    """
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.05, 0.95, n_sites)
    a, b = p * (1 - fst) / fst, (1 - p) * (1 - fst) / fst
    return np.vstack([(rng.random((n, n_sites)) < rng.beta(a, b)).astype(int)
                      for n in sizes])


def dapc_k(st, g):
    """k chosen by DAPC for genotypes g, on the PCs that run_dapc uses."""
    from sklearn.decomposition import PCA

    pca = PCA(n_components=min(10, *g.shape), random_state=42).fit(g)
    n_pcs = st.dapc_n_pcs(pca.explained_variance_ratio_, len(g))
    return st.choose_dapc_clusters(pca.transform(g)[:, :n_pcs])[1]


@pytest.mark.parametrize("sizes", [[30, 30], [10, 10], [40, 15], [46, 46]])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dapc_finds_two_populations(st, sizes, seed):
    """Two populations give k = 2 (the old k >= 3 and RSS BIC gave 3..9)."""
    assert dapc_k(st, simulated_genotypes(sizes, seed=seed)) == 2


@pytest.mark.parametrize("sizes", [[20, 20, 20], [8, 8, 8]])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dapc_finds_three_populations(st, sizes, seed):
    assert dapc_k(st, simulated_genotypes(sizes, seed=seed)) == 3


def test_dapc_finds_four_and_five_populations(st):
    assert dapc_k(st, simulated_genotypes([15] * 4)) == 4
    assert dapc_k(st, simulated_genotypes([10] * 5)) == 5


def test_choose_dapc_clusters_two_and_three_blobs(st):
    rng = np.random.default_rng(3)
    two = np.vstack([c + rng.normal(0, 1, (20, 4)) for c in ([0] * 4, [12] * 4)])
    labels, k = st.choose_dapc_clusters(two)
    assert k == 2
    assert sorted(np.bincount(labels)) == [20, 20]
    centres = np.array([[0, 0, 0], [12, 0, 0], [0, 12, 0]])
    three = np.vstack([c + rng.normal(0, 1, (15, 3)) for c in centres])
    assert st.choose_dapc_clusters(three)[1] == 3


def test_kmeans_bic_is_gaussian_mixture_bic(st):
    """kmeans_bic equals -2 log L + (k d + k) log n of the stated mixture."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (12, 2))
    labels = np.array([0] * 5 + [1] * 7)
    centers = np.array([x[labels == j].mean(axis=0) for j in (0, 1)])
    rss = sum(((x[labels == j] - centers[j]) ** 2).sum() for j in (0, 1))
    var = rss / (12 * 2)
    dens = sum(w * multivariate_normal(c, var * np.eye(2)).pdf(x)
               for w, c in zip((5 / 12, 7 / 12), centers))
    expected = -2 * np.log(dens).sum() + (2 * 2 + 2) * np.log(12)
    assert st.kmeans_bic(x, centers, labels, rss) == pytest.approx(expected)


def test_run_dapc_two_clusters_plots_one_axis(st, tmp_path):
    """k = 2: one discriminant axis, written and plotted without DAPC2."""
    import pandas as pd
    from sklearn.decomposition import PCA

    g = simulated_genotypes([12, 12], n_sites=500)
    samples = [f"s{i}" for i in range(len(g))]
    meta = pd.DataFrame({"pop": ["A"] * 12 + ["B"] * 11 + [np.nan]},
                        index=pd.Index(samples, name="strain"))
    pca = PCA(n_components=10, random_state=42).fit(g)
    paths = ensure_output_dirs(tmp_path / "ex")
    labels = st.run_dapc(pca, pca.transform(g), samples, meta, paths)
    assert labels is not None and len(np.unique(labels)) == 2
    dapc = pd.read_csv(tmp_path / "results" / "ex.dapc.tsv", sep="\t", index_col=0)
    assert list(dapc.columns) == ["DAPC1"]
    # the axis separates the two clusters completely
    a, b = (dapc["DAPC1"][labels == j] for j in (0, 1))
    assert a.max() < b.min() or b.max() < a.min()
    for stem in ("dapc.clusters", "dapc.pop", "dapc.pop.annotated"):
        assert (tmp_path / "results" / "png" / f"ex.{stem}.png").exists()
        assert (tmp_path / "results" / "svg" / f"ex.{stem}.svg").exists()


@pytest.mark.parametrize("n", [20, 30, 60])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_dapc_unstructured_population_gives_k1(st, n, seed):
    """One panmictic population: BIC supports no structure (k = 1)."""
    assert dapc_k(st, simulated_genotypes([n], seed=seed)) == 1


def test_choose_dapc_clusters_one_blob(st):
    rng = np.random.default_rng(4)
    labels, k = st.choose_dapc_clusters(rng.normal(0, 1, (40, 4)))
    assert k == 1
    assert labels.tolist() == [0] * 40


def test_single_cluster_bic_is_gaussian_bic(st):
    """k = 1: -2 log L of one spherical Gaussian + (d + 1) log n."""
    from scipy.stats import multivariate_normal

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (12, 3))
    var = ((x - x.mean(axis=0)) ** 2).sum() / (12 * 3)
    log_lik = multivariate_normal(x.mean(axis=0), var * np.eye(3)).logpdf(x).sum()
    expected = -2 * log_lik + (3 + 1) * np.log(12)
    assert st.single_cluster_bic(x) == pytest.approx(expected)


def test_run_dapc_unstructured_writes_one_cluster(st, tmp_path, caplog):
    """k = 1: no LDA; dapc.tsv has cluster 1 and an empty DAPC1; a note figure."""
    import pandas as pd
    from sklearn.decomposition import PCA

    g = simulated_genotypes([30], n_sites=1000, seed=5)
    samples = [f"s{i}" for i in range(len(g))]
    meta = pd.DataFrame({"pop": ["A"] * 30}, index=pd.Index(samples, name="strain"))
    pca = PCA(n_components=10, random_state=42).fit(g)
    paths = ensure_output_dirs(tmp_path / "ex")
    with caplog.at_level("INFO", logger="structure"):
        labels = st.run_dapc(pca, pca.transform(g), samples, meta, paths)
    assert labels is not None and labels.tolist() == [0] * 30
    assert "No population structure supported by BIC (k=1)" in caplog.text
    dapc = pd.read_csv(tmp_path / "results" / "ex.dapc.tsv", sep="\t", index_col=0)
    assert list(dapc.columns) == ["DAPC1", "cluster"]
    assert list(dapc.index) == samples
    assert dapc["DAPC1"].isna().all() and (dapc["cluster"] == 1).all()
    for kind in ("png", "svg"):
        assert (tmp_path / "results" / kind / f"ex.dapc.clusters.{kind}").exists()
