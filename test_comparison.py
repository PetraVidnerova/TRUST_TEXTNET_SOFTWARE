"""
Tests for the comparison family on the configuration layer (story 8c, CAP-11).

Covers `comparison.py` and the four scripts that compare every space and the
coupling graph side by side (`compare_three_graphs.py`,
`compare_fixed_density.py`, `compare_knn.py`, `threshold_sweep.py`) on the
synthetic 24-paper corpus of `test_analysis.py`, extended with a fine-tuned
array and a small coupling matrix, each with a build record written by
`alignment.write_build_record` — no model, no GPU:

  * default                  → every column present, metric values those of the
                               scripts' own functions on the raw arrays; each
                               column names its scoring space (coupling → semantic)
  * space disabled / unbuilt → its column omitted; reason in stdout, txt and tex
  * coupling unbuilt         → coupling column omitted, reason stated
  * semantic disabled        → coupling structural rows kept, silhouette and
                               Davies--Bouldin `--`, reason stated
  * diverged / unrecorded    → non-zero with the guard's text, nothing written
  * threshold override       → --sim-threshold moves semantic and fine-tuned only
  * nothing to compare       → non-zero naming the keys, nothing written

Run with:
    uv run python3 -m pytest test_comparison.py
"""
import json
import shutil
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import alignment
import comparison
import compare_fixed_density
import compare_knn
import compare_three_graphs
import corpus_config
import paper_identity
import threshold_sweep
from test_analysis import CONFIG, _built, snapshot   # noqa: F401 — fixture
from test_identity import derived, read_csv, run

ID = paper_identity.ID_COLUMN
SCRIPTS = ["compare_three_graphs.py", "compare_fixed_density.py",
           "compare_knn.py", "threshold_sweep.py"]
# Small grids keep each run quick on 24 papers.
SCRIPT_ARGS = {
    "compare_three_graphs.py": (),
    "compare_fixed_density.py": ("--densities", "0.05", "0.2"),
    "compare_knn.py": ("--ks", "3", "5"),
    "threshold_sweep.py": ("--percentiles", "5", "20"),
}
OUTPUTS = {
    "compare_three_graphs.py": ["three_graph_comparison.txt",
                                "three_graph_comparison.tex",
                                "three_graph_comparison.png"],
    "compare_fixed_density.py": [f"fixed_density_comparison.{e}"
                                 for e in ("csv", "txt", "tex", "png")],
    "compare_knn.py": [f"knn_comparison.{e}" for e in ("csv", "txt", "tex", "png")],
    "threshold_sweep.py": ["threshold_sweep.csv", "threshold_sweep.png",
                           "modularity_sweep.png", "lcc_sweep.png",
                           "silhouette_sweep.png", "davies_bouldin_sweep.png"],
}


def configure(root: Path, *, semantic: str = "", finetuned: str = "",
              lexical: str = "") -> None:
    """The analysis corpus's config with per-space extras.

    The "semantic" and "fine-tuned" vectors here are TF-IDF ones, so both carry
    the lexical cut rather than SPECTER2's 0.94.
    """
    text = textwrap.dedent(CONFIG)
    if lexical:
        text = text.replace("[spaces.lexical]\n", f"[spaces.lexical]\n{lexical}\n")
    text += f"\n[spaces.semantic]\nthreshold = 0.08\n{semantic}\n"
    text += f"\n[spaces.finetuned]\nthreshold = 0.08\n{finetuned}\n"
    (root / "corpus.toml").write_text(text, encoding="utf-8")


def load_cfg(root: Path):
    return corpus_config.load_config(root / "corpus.toml")


def index_ids(root: Path) -> list[str]:
    return [row[ID] for row in read_csv(derived(root, "specter2_index.csv"))]


def toy_coupling(n: int) -> sp.csr_matrix:
    """A symmetric shared-reference-count matrix with a zero diagonal."""
    rng = np.random.default_rng(3)
    dense = rng.integers(0, 4, size=(n, n)) * (rng.random((n, n)) < 0.3)
    dense = np.triu(dense, 1)
    return sp.csr_matrix(dense + dense.T)


@pytest.fixture(scope="session")
def _compare_built(_built, tmp_path_factory):
    root = Path(shutil.copytree(_built, tmp_path_factory.mktemp("compare") / "corpus"))
    configure(root)
    cfg = load_cfg(root)
    ids = index_ids(root)
    lexical = np.load(derived(root, "tfidf_embeddings.npy"))
    # Every space gets its own array, so a test can tell which feeds which column.
    rng = np.random.default_rng(5)
    np.save(derived(root, "specter2_embeddings.npy"),
            (lexical + 0.02 * rng.random(lexical.shape)).astype(np.float32))
    alignment.write_build_record(cfg, "semantic_embeddings", ids, source="test")
    np.save(derived(root, "specter2finetuned_embeddings.npy"),
            (lexical + 0.01 * rng.random(lexical.shape)).astype(np.float32))
    alignment.write_build_record(cfg, "finetuned_embeddings", ids, source="test")
    sp.save_npz(derived(root, "Mini_coupling.npz"), toy_coupling(len(ids)))
    alignment.write_build_record(cfg, "coupling_npz", ids, source="test")
    return root


@pytest.fixture
def corpus(_compare_built, tmp_path):
    return Path(shutil.copytree(_compare_built, tmp_path / "corpus"))


def text_of(root: Path, name: str) -> str:
    return derived(root, name).read_text(encoding="utf-8")


def csv_of(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(derived(root, name), keep_default_na=False,
                       na_values=[""])


# ── comparison.py units ──────────────────────────────────────────────────────

def test_scoring_space_names_semantic_for_coupling():
    assert comparison.scoring_space("coupling") == "semantic"
    for space in corpus_config.SPACE_NAMES:
        assert comparison.scoring_space(space) == space
    with pytest.raises(KeyError):
        comparison.scoring_space("emb")


def test_labels_are_todays():
    assert [comparison.label(c) for c in comparison.COLUMN_ORDER] == \
        ["Coupling", "TF-IDF", "SPECTER2", "Fine-tuned"]


def test_threshold_is_per_space_and_a_flag_overrides(corpus):
    cfg = load_cfg(corpus)
    assert comparison.threshold(cfg, "lexical") == 0.08
    assert comparison.threshold(cfg, "semantic") == 0.08
    assert comparison.threshold(cfg, "semantic", 0.9) == 0.9
    defaults = corpus_config.load_config(cwd=corpus / "derived")   # no corpus.toml
    assert comparison.threshold(defaults, "semantic") == 0.94
    assert comparison.threshold(defaults, "lexical") == 0.10


def test_output_path_defaults_under_output_dir(corpus, monkeypatch):
    monkeypatch.chdir(corpus)
    cfg = load_cfg(corpus)
    assert comparison.output_path(cfg, None, "x.csv") == str(Path("derived") / "x.csv")
    assert comparison.output_path(cfg, "elsewhere/y.csv", "x.csv") == "elsewhere/y.csv"
    monkeypatch.chdir(corpus / "derived")
    defaults = corpus_config.load_config()
    assert comparison.output_path(defaults, None, "x.csv") == "x.csv"


def test_tex_escape():
    assert comparison.tex_escape("a_b [x] 50% — c") == r"a\_b [x] 50\% --- c"


def test_load_returns_guarded_spaces_in_order(corpus, monkeypatch):
    monkeypatch.chdir(corpus)
    loaded = comparison.load(load_cfg(corpus), printer=lambda *_: None)
    assert list(loaded.spaces) == list(corpus_config.SPACE_NAMES)
    assert loaded.columns == ["coupling", "lexical", "semantic", "finetuned"]
    assert loaded.coupling is not None and loaded.coupling.shape == (24, 24)
    assert loaded.skipped == {}
    assert loaded.scored_in("coupling") == "semantic"
    assert loaded.scoring("coupling") is loaded.spaces["semantic"]
    assert loaded.paper_ids == index_ids(corpus)


def test_load_without_coupling_skips_nothing_for_it(corpus, monkeypatch):
    monkeypatch.chdir(corpus)
    loaded = comparison.load(load_cfg(corpus), coupling=False, printer=lambda *_: None)
    assert loaded.coupling is None and "coupling" not in loaded.skipped
    assert "coupling" not in loaded.columns


# ── Default ──────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("script", SCRIPTS)
def test_default_writes_every_column_under_output_dir(corpus, script):
    run(script, *SCRIPT_ARGS[script], cwd=corpus)
    for name in OUTPUTS[script]:
        assert derived(corpus, name).exists(), name
        assert not (corpus / name).exists(), name
    for name in OUTPUTS[script]:
        if name.endswith(".csv"):
            df = csv_of(corpus, name)
            assert list(dict.fromkeys(df["method"])) == \
                ["Coupling", "TF-IDF", "SPECTER2", "Fine-tuned"]
            scored = dict(zip(df["method"], df["scored_in"]))
            assert scored == {"Coupling": "semantic", "TF-IDF": "lexical",
                              "SPECTER2": "semantic", "Fine-tuned": "finetuned"}
        if name.endswith(".txt"):
            line = next(l for l in text_of(corpus, name).splitlines()
                        if l.startswith("Scored in"))
            assert line.split()[2:] == ["semantic", "lexical", "semantic", "finetuned"]
        if name.endswith(".tex"):
            assert "Scored in" in text_of(corpus, name)


def raw_inputs(root: Path) -> dict:
    """Column → (its own array or coupling matrix, the array it is scored in)."""
    arrays = {space: np.load(derived(root, name)).astype(np.float32) for space, name in [
        ("lexical", "tfidf_embeddings.npy"),
        ("semantic", "specter2_embeddings.npy"),
        ("finetuned", "specter2finetuned_embeddings.npy")]}
    out = {comparison.label(space): (a, a) for space, a in arrays.items()}
    out["Coupling"] = (sp.load_npz(derived(root, "Mini_coupling.npz")), arrays["semantic"])
    return out


def assert_metrics(df, method, expected):
    for key, value in expected.items():
        assert df.loc[method, key] == pytest.approx(value, nan_ok=True), (method, key)


def test_fixture_spaces_are_distinct(corpus):
    arrays = [a for label, (a, _) in raw_inputs(corpus).items() if label != "Coupling"]
    for i in range(len(arrays)):
        for j in range(i + 1, len(arrays)):
            assert not np.array_equal(arrays[i], arrays[j])


def test_knn_values_are_the_scripts_own(corpus):
    """The converted loader feeds the unchanged metric functions the right arrays."""
    run("compare_knn.py", "--ks", "3", cwd=corpus)
    df = csv_of(corpus, "knn_comparison.csv").set_index("method")
    n = 24
    for method, (raw, score) in raw_inputs(corpus).items():
        sim = (compare_knn.coupling_matrix(raw, n) if method == "Coupling"
               else compare_knn.cosine_matrix(raw))
        assert_metrics(df, method, compare_knn.metrics_for_graph(
            compare_knn.knn_graph(sim, 3, n), score, 1.0, 42))


def test_fixed_density_values_are_the_scripts_own(corpus):
    run("compare_fixed_density.py", "--densities", "0.05", cwd=corpus)
    df = csv_of(corpus, "fixed_density_comparison.csv").set_index("method")
    n = 24
    k = int(round(0.05 * (n * (n - 1) // 2)))
    for method, (raw, score) in raw_inputs(corpus).items():
        rows, cols, w = (compare_fixed_density.ranked_coupling_edges(raw)
                         if method == "Coupling"
                         else compare_fixed_density.ranked_sim_edges(raw, n))
        graph = compare_fixed_density.top_k_graph(rows, cols, w, k, n)
        assert_metrics(df, method, compare_fixed_density.metrics_for_graph(
            graph, score, 1.0, 42, k))


def test_threshold_sweep_values_are_the_scripts_own(corpus):
    run("threshold_sweep.py", "--percentiles", "20", cwd=corpus)
    df = csv_of(corpus, "threshold_sweep.csv").set_index("method")
    for method, (raw, score) in raw_inputs(corpus).items():
        rows, cols, w = (threshold_sweep.ranked_coupling_edges(raw)
                         if method == "Coupling"
                         else threshold_sweep.ranked_sim_edges(raw))
        [rec] = threshold_sweep.sweep_method(rows, cols, w, score, 24, [20.0],
                                             1.0, 42, method)
        assert df.loc[method, "k_edges"] == rec["k"]
        assert df.loc[method, "actual_edges"] == rec["edges"]
        for key in ("lcc", "modularity", "silhouette", "davies_bouldin"):
            assert df.loc[method, key] == pytest.approx(rec[key], nan_ok=True), \
                (method, key)


def test_three_graphs_values_are_the_scripts_own(corpus):
    run("compare_three_graphs.py", cwd=corpus)
    lines = text_of(corpus, "three_graph_comparison.txt").splitlines()
    header = lines[0].split()[1:]
    table = {l[:42].strip(): dict(zip(header, l[42:].split()))
             for l in lines[2:] if l[:42].strip()}
    for method, (raw, score) in raw_inputs(corpus).items():
        if method == "Coupling":
            expected = compare_three_graphs.column_for_coupling(raw, 2, score, 1.0, 42, 24)
        else:
            expected = compare_three_graphs.column_for_sim(method, raw, 0.08, 1.0, 42)
        assert int(table["Edges (thresholded)"][method]) == expected["edges"], method
        assert table["Modularity (thresholded)"][method] == \
            compare_three_graphs.fmt(expected["modularity"], "f4"), method


def test_three_graphs_reports_thresholds_per_space(corpus):
    result = run("compare_three_graphs.py", cwd=corpus)
    assert "TF-IDF (lexical) at cosine similarity >= 0.08" in result.stdout
    assert "SPECTER2 (semantic) at cosine similarity >= 0.08" in result.stdout
    assert "coupling at >= 2 shared references" in result.stdout


# ── Disabled or unbuilt space ────────────────────────────────────────────────

def _assert_omitted(corpus, result, script, label, reason):
    assert reason in result.stdout
    for name in OUTPUTS[script]:
        if name.endswith((".txt", ".tex")):
            text = text_of(corpus, name)
            key = comparison.tex_escape(reason) if name.endswith(".tex") else reason
            assert key in text, name
            header = next(l for l in text.splitlines() if l.startswith("Metric"))
            assert label not in header, name
        if name.endswith(".csv"):
            assert label not in set(csv_of(corpus, name)["method"])


@pytest.mark.parametrize("script", SCRIPTS)
def test_disabled_space_drops_its_column_with_the_reason(corpus, script):
    configure(corpus, finetuned="enabled = false")
    result = run(script, *SCRIPT_ARGS[script], cwd=corpus)
    _assert_omitted(corpus, result, script, "Fine-tuned",
                    "[spaces.finetuned].enabled = false")


@pytest.mark.parametrize("script", ["compare_knn.py", "compare_three_graphs.py"])
def test_unbuilt_space_drops_its_column_naming_the_build_step(corpus, script):
    derived(corpus, "specter2finetuned_embeddings.npy").unlink()
    result = run(script, *SCRIPT_ARGS[script], cwd=corpus)
    _assert_omitted(corpus, result, script, "Fine-tuned",
                    "[spaces.finetuned] has no array")
    assert "embed_specter2.py --finetuned" in result.stdout


@pytest.mark.parametrize("script", SCRIPTS)
def test_unbuilt_coupling_drops_its_column(corpus, script):
    derived(corpus, "Mini_coupling.npz").unlink()
    result = run(script, *SCRIPT_ARGS[script], cwd=corpus)
    _assert_omitted(corpus, result, script, "Coupling",
                    "[artifacts].coupling_npz has no matrix")
    assert "compute_coupling.py" in result.stdout


# ── Semantic disabled, coupling present ──────────────────────────────────────

def test_semantic_disabled_keeps_coupling_structure_without_scores(corpus):
    configure(corpus, semantic="enabled = false")
    result = run("compare_three_graphs.py", cwd=corpus)
    reason = "[spaces.semantic].enabled = false"
    assert reason in result.stdout
    lines = text_of(corpus, "three_graph_comparison.txt").splitlines()
    header = lines[0].split()
    assert header == ["Metric", "Coupling", "TF-IDF", "Fine-tuned"]
    row = {l[:42].strip(): l[42:].split() for l in lines[2:] if l[:42].strip()}
    assert row["Edges (thresholded)"][0] != "--"
    assert int(row["Edges (thresholded)"][0]) > 0
    assert row["Modularity (thresholded)"][0] != "--"
    assert row["Silhouette (thresholded)"][0] == "--"
    assert row["Davies–Bouldin (thresholded)"][0] == "--"
    assert row["Scored in"] == ["--", "lexical", "finetuned"]
    txt = "\n".join(lines)
    assert "scored in the semantic space, which is not loaded" in txt
    assert "it is scored in the semantic space" not in txt
    assert "coupling communities in the semantic space" not in \
        text_of(corpus, "three_graph_comparison.tex")
    assert reason in txt
    assert comparison.tex_escape(reason) in text_of(corpus, "three_graph_comparison.tex")


@pytest.mark.parametrize("script,csv,edges", [
    ("compare_fixed_density.py", "fixed_density_comparison.csv", "edges"),
    ("compare_knn.py", "knn_comparison.csv", "edges"),
    ("threshold_sweep.py", "threshold_sweep.csv", "actual_edges"),
])
def test_semantic_disabled_leaves_coupling_scores_empty_in_csv(corpus, script, csv, edges):
    configure(corpus, semantic="enabled = false")
    run(script, *SCRIPT_ARGS[script], cwd=corpus)
    df = csv_of(corpus, csv)
    coupling = df[df["method"] == "Coupling"]
    assert len(coupling) == 2
    assert coupling["silhouette"].isna().all()
    assert coupling["davies_bouldin"].isna().all()
    assert coupling["scored_in"].isna().all()
    assert (coupling[edges] > 0).all()
    assert "SPECTER2" not in set(df["method"])


# ── Diverged or unrecorded ───────────────────────────────────────────────────

def swap_record_ids(root: Path, name: str) -> None:
    path = derived(root, name)
    rec = json.loads(path.read_text())
    rec["paper_ids"][0], rec["paper_ids"][1] = rec["paper_ids"][1], rec["paper_ids"][0]
    path.write_text(json.dumps(rec))


@pytest.mark.parametrize("script", SCRIPTS)
@pytest.mark.parametrize("record", ["Mini_coupling.record.json",
                                    "specter2finetuned_embeddings.record.json"])
def test_diverged_input_is_refused_writing_nothing(corpus, script, record):
    swap_record_ids(corpus, record)
    before = snapshot(corpus)
    result = run(script, *SCRIPT_ARGS[script], cwd=corpus, expect=2)
    assert "order differs" in result.stderr
    assert snapshot(corpus) == before


@pytest.mark.parametrize("record", ["Mini_coupling.record.json",
                                    "tfidf_embeddings.record.json"])
def test_unrecorded_input_is_refused_writing_nothing(corpus, record):
    derived(corpus, record).unlink()
    before = snapshot(corpus)
    result = run("compare_knn.py", *SCRIPT_ARGS["compare_knn.py"], cwd=corpus, expect=2)
    assert "no build record" in result.stderr
    assert snapshot(corpus) == before


# ── Threshold override ───────────────────────────────────────────────────────

def test_sim_threshold_overrides_semantic_and_finetuned_only(corpus):
    result = run("compare_three_graphs.py", "--sim-threshold", "0.9", cwd=corpus)
    assert "SPECTER2 (semantic) at cosine similarity >= 0.9;" in result.stdout
    assert "Fine-tuned (finetuned) at cosine similarity >= 0.9." in result.stdout
    assert "TF-IDF (lexical) at cosine similarity >= 0.08;" in result.stdout
    tex = text_of(corpus, "three_graph_comparison.tex")
    assert r"TF-IDF (lexical) at cosine similarity $\geq$ 0.08" in tex


def test_tfidf_threshold_overrides_lexical_only(corpus):
    result = run("compare_three_graphs.py", "--tfidf-threshold", "0.2", cwd=corpus)
    assert "TF-IDF (lexical) at cosine similarity >= 0.2;" in result.stdout
    assert "SPECTER2 (semantic) at cosine similarity >= 0.08;" in result.stdout


# ── Nothing to compare ───────────────────────────────────────────────────────

@pytest.mark.parametrize("script", SCRIPTS)
def test_nothing_to_compare_is_refused_naming_the_keys(corpus, script):
    configure(corpus, semantic="enabled = false", finetuned="enabled = false")
    derived(corpus, "tfidf_embeddings.npy").unlink()
    derived(corpus, "Mini_coupling.npz").unlink()
    before = snapshot(corpus)
    result = run(script, *SCRIPT_ARGS[script], cwd=corpus, expect=2)
    assert "nothing to compare" in result.stderr
    for key in ("[spaces.semantic].enabled", "[spaces.finetuned].enabled",
                "[spaces.lexical]", "[artifacts].coupling_npz"):
        assert key in result.stderr, key
    assert snapshot(corpus) == before


# ── Explicit output flags ────────────────────────────────────────────────────

def test_explicit_output_flag_is_used_as_given(corpus):
    run("compare_knn.py", "--ks", "3", "--csv", "mine.csv", cwd=corpus)
    assert (corpus / "mine.csv").exists()
    assert not derived(corpus, "knn_comparison.csv").exists()
    assert derived(corpus, "knn_comparison.txt").exists()


def test_sweep_out_prefix_places_every_figure_beside_it(corpus):
    run("threshold_sweep.py", *SCRIPT_ARGS["threshold_sweep.py"],
        "--out-prefix", "figs/x", cwd=corpus)
    pngs = ["x.png", "modularity_sweep.png", "lcc_sweep.png",
            "silhouette_sweep.png", "davies_bouldin_sweep.png"]
    for name in pngs:
        assert (corpus / "figs" / name).exists(), name
        assert not derived(corpus, name).exists(), name
    assert not derived(corpus, "threshold_sweep.png").exists()
    assert derived(corpus, "threshold_sweep.csv").exists()
