"""
Tests for the supporting exports on the configuration layer (story 8b, CAP-10).

Covers `export_gephi.py` and `export_keyword_graph.py` on the synthetic 24-paper
corpus of `test_analysis.py` (its semantic "array" is the TF-IDF one, with its
own build record, at threshold 0.08) — no model, no GPU:

  * Gephi default          → GEXF at the space's artifact path, nodes named by
                             paper_id, edges = graph_construction.threshold_edges
                             at the configured threshold
  * Gephi --threshold      → the override wins
  * Gephi kNN              → kNN edges, and the log says so
  * Gephi disabled / unbuilt / diverged / no ids
                           → non-zero, reason printed, nothing written
  * keyword graph          → HTML at keyword_graph_html; two runs byte-identical
  * keyword graph empty    → non-zero naming both [viewer] cuts, nothing written

Run with:
    uv run python3 -m pytest test_exports.py
"""
import csv
import shutil
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from corpus_network import graph_construction
from corpus_network import paper_identity
from test_analysis import _built, configure, snapshot   # noqa: F401 — fixture
from test_identity import derived, read_csv, run, write_csv

ID = paper_identity.ID_COLUMN
GEXF = "Mini_graph.gexf"
KEYWORD_HTML = "keyword_graph.html"


@pytest.fixture
def corpus(_built, tmp_path):
    return Path(shutil.copytree(_built, tmp_path / "corpus"))


def index_ids(root: Path) -> list[str]:
    return [row[ID] for row in read_csv(derived(root, "Mini_semantic_index.csv"))]


def semantic_array(root: Path) -> np.ndarray:
    return np.load(derived(root, "Mini_semantic_embeddings.npy"))


def gexf_edges(root: Path) -> dict[frozenset, float]:
    graph = nx.read_gexf(derived(root, GEXF))
    return {frozenset((u, v)): d["weight"] for u, v, d in graph.edges(data=True)}


def expected_edges(root: Path, edges) -> set[frozenset]:
    ids = index_ids(root)
    return {frozenset((ids[i], ids[j])) for i, j, _ in edges}


# ── Gephi ────────────────────────────────────────────────────────────────────

def test_gephi_default_uses_the_configured_threshold_and_paper_ids(corpus):
    result = run("export_gephi.py", cwd=corpus)
    assert "threshold >= 0.08" in result.stdout
    graph = nx.read_gexf(derived(corpus, GEXF))
    ids = index_ids(corpus)
    assert set(graph.nodes()) == set(ids)
    expected = graph_construction.threshold_edges(semantic_array(corpus), 0.08)
    assert expected, "the fixture should produce edges at 0.08"
    got = gexf_edges(corpus)
    assert set(got) == expected_edges(corpus, expected)
    for i, j, w in expected:
        assert got[frozenset((ids[i], ids[j]))] == pytest.approx(w, abs=1e-6)
    assert f"File → Open → {Path('derived') / GEXF}" in result.stdout


def test_gephi_threshold_override_wins(corpus):
    run("export_gephi.py", "--threshold", "0.5", cwd=corpus)
    expected = graph_construction.threshold_edges(semantic_array(corpus), 0.5)
    assert set(gexf_edges(corpus)) == expected_edges(corpus, expected)
    default = graph_construction.threshold_edges(semantic_array(corpus), 0.08)
    assert len(expected) < len(default)


def test_gephi_knn_strategy_is_honoured_and_logged(corpus):
    configure(corpus, 'strategy = "knn"\nknn_k = 3\n')
    result = run("export_gephi.py", "--threshold", "0.99", cwd=corpus)
    assert "kNN, k=3" in result.stdout
    assert "ignored" in result.stdout
    expected = graph_construction.knn_edges(semantic_array(corpus), 3)
    assert set(gexf_edges(corpus)) == expected_edges(corpus, expected)


def _refused(corpus, *expected_text):
    before = snapshot(corpus)
    result = run("export_gephi.py", cwd=corpus, expect=2)
    for text in expected_text:
        assert text in result.stderr, result.stderr
    assert snapshot(corpus) == before
    assert not derived(corpus, GEXF).exists()
    assert not derived(corpus, "Mini_layout.csv").exists()
    return result


def test_gephi_disabled_space_is_refused(corpus):
    configure(corpus, "enabled = false\n")
    _refused(corpus, "[spaces.semantic].enabled = false")


def test_gephi_unbuilt_space_is_refused(corpus):
    derived(corpus, "Mini_semantic_embeddings.npy").unlink()
    _refused(corpus, "has no array", "embed_specter2.py")


def test_gephi_diverged_space_is_refused(corpus):
    np.save(derived(corpus, "Mini_semantic_embeddings.npy"), semantic_array(corpus)[:-1])
    _refused(corpus, "not aligned", "row count differs")


def test_gephi_index_without_ids_is_refused(corpus):
    path = derived(corpus, "Mini_semantic_index.csv")
    rows = read_csv(path)
    write_csv(path, [{k: v for k, v in row.items() if k != ID} for row in rows])
    _refused(corpus, "migrate_identity.py")


def test_gephi_year_colours_come_from_the_viewer_bounds(corpus):
    configure(corpus, "\n[viewer]\nyear_min = 2005\nyear_max = 2015\n")
    path = derived(corpus, "Mini_semantic_index.csv")
    rows = read_csv(path)
    blank = rows[0][ID]
    rows[0]["year"] = ""
    write_csv(path, rows)
    by_year = {row["year"]: row[ID] for row in rows[1:]}
    run("export_gephi.py", cwd=corpus)
    graph = nx.read_gexf(derived(corpus, GEXF))

    def rgb(pid):
        c = graph.nodes[pid]["viz"]["color"]
        return (int(c["r"]), int(c["g"]), int(c["b"]))

    assert rgb(by_year["2005"]) == (30, 100, 220)       # year_min: blue
    assert rgb(by_year["2015"]) == (250, 40, 30)        # year_max: orange
    assert rgb(blank) == (136, 136, 136)                # no year: grey


def test_gephi_year_colours_span_the_corpus_when_unset(corpus):
    """No [viewer] years: the range is the corpus's own min / max year."""
    assert "year_min" not in (corpus / "corpus.toml").read_text(encoding="utf-8")
    path = derived(corpus, "Mini_semantic_index.csv")
    rows = read_csv(path)
    rows[0]["year"] = ""                                 # blanks are ignored
    write_csv(path, rows)
    years = sorted(int(row["year"]) for row in rows[1:])
    oldest = next(row[ID] for row in rows[1:] if int(row["year"]) == years[0])
    newest = next(row[ID] for row in rows[1:] if int(row["year"]) == years[-1])
    assert years[0] < years[-1]
    run("export_gephi.py", cwd=corpus)
    graph = nx.read_gexf(derived(corpus, GEXF))

    def rgb(pid):
        c = graph.nodes[pid]["viz"]["color"]
        return (int(c["r"]), int(c["g"]), int(c["b"]))

    assert rgb(oldest) == (30, 100, 220)
    assert rgb(newest) == (250, 40, 30)


def test_gephi_other_space_writes_its_own_file(corpus):
    # A lexical cut distinct from the semantic space's 0.08, so the edges prove
    # which space's threshold was used.
    toml = corpus / "corpus.toml"
    text = toml.read_text(encoding="utf-8")
    lexical_section = text.index("[spaces.lexical]")
    cut = text.index("threshold = 0.08", lexical_section)
    assert cut < text.index("[spaces.semantic]")
    toml.write_text(text[:cut] + "threshold = 0.2" + text[cut + 16:], encoding="utf-8")

    semantic = derived(corpus, GEXF)
    assert not semantic.exists()
    result = run("export_gephi.py", "--space", "lexical", cwd=corpus)
    assert not semantic.exists()
    assert "threshold >= 0.2" in result.stdout
    graph = nx.read_gexf(derived(corpus, "Mini_graph_tfidf.gexf"))
    lexical = np.load(derived(corpus, "Mini_lexical_embeddings.npy"))
    expected = graph_construction.threshold_edges(lexical, 0.2)
    assert expected != graph_construction.threshold_edges(lexical, 0.08)
    assert {frozenset(e) for e in graph.edges()} == expected_edges(corpus, expected)


# ── Keyword graph ────────────────────────────────────────────────────────────

def write_keywords(root: Path) -> None:
    """Keywords with a year: the first five abstract words of each paper."""
    rows = read_csv(derived(root, "Mini.csv"))
    path = derived(root, "Mini_keywords.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[ID, "year", "title", "keywords"])
        writer.writeheader()
        for row in rows:
            writer.writerow({ID: row[ID], "year": row["year"], "title": row["title"],
                             "keywords": ";".join(row["abstract"].split()[:5])})


def test_keyword_graph_is_written_and_deterministic(corpus):
    write_keywords(corpus)
    out = derived(corpus, KEYWORD_HTML)
    run("export_keyword_graph.py", cwd=corpus)
    first = out.read_bytes()
    out.unlink()
    run("export_keyword_graph.py", cwd=corpus)    # a new process, a new hash seed
    assert out.read_bytes() == first
    assert b"const RAW = " in first


@pytest.mark.parametrize("key", ["keyword_graph_min_docs",
                                 "keyword_graph_min_cooccurrence"])
def test_keyword_graph_empty_is_refused_naming_both_cuts(corpus, key):
    write_keywords(corpus)
    configure(corpus, f"\n[viewer]\n{key} = 1000\n")
    result = run("export_keyword_graph.py", cwd=corpus, expect=2)
    assert "[viewer].keyword_graph_min_docs" in result.stderr
    assert "[viewer].keyword_graph_min_cooccurrence" in result.stderr
    assert not derived(corpus, KEYWORD_HTML).exists()


def test_keyword_graph_without_a_keywords_table_is_refused(corpus):
    derived(corpus, "Mini_keywords.csv").unlink(missing_ok=True)
    result = run("export_keyword_graph.py", cwd=corpus, expect=2)
    assert "extract_keywords.py" in result.stderr
    assert not derived(corpus, KEYWORD_HTML).exists()
