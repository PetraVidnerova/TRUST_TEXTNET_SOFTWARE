"""
Tests for the analysis stages per representation space (story 8, CAP-6).

Covers clustering and topic modelling against `[spaces.<name>].enabled`, the
alignment guard, and the provenance record, on a synthetic 24-paper corpus
whose semantic "array" is the TF-IDF one (same row order, its own build
record) — no model, no GPU:

  * disabled, asked for by name   → refused non-zero naming the key; nothing written
  * disabled, under `all`         → its columns dropped, the rest run, reason printed
  * unbuilt                       → `all` skips it, by name refuses; reason names
                                    the build step
  * diverged / no build record    → refused before any fit
  * provenance                    → the clusters record maps each computed column
                                    to space, method, params, input digest, time;
                                    entries of vanished columns are pruned
  * topics                        → documents joined to array rows by paper_id;
                                    the entry names the labels file; a missing
                                    paper refuses
  * paper pages                   → lexical columns listed; a disabled space's
                                    columns omitted

Run with:
    uv run python3 -m pytest test_analysis.py
"""
import hashlib
import json
import shutil
import textwrap
from pathlib import Path

import pytest

from corpus_network import analysis_record
from corpus_network import paper_identity
from test_identity import (CONNECTED_CONFIG, connected_rows, derived, make_corpus,
                           page_for, read_csv, run, write_csv)

ID = paper_identity.ID_COLUMN
TABLE = "Mini_clusters.csv"
RECORD = "Mini_clusters.record.json"

# The connected corpus's clustering settings, plus UMAP neighbourhoods small
# enough for 24 papers in the semantic and keyword spaces too.
CONFIG = CONNECTED_CONFIG.replace(
    "    umap_n_neighbors_lexical = 5",
    "    umap_n_neighbors_lexical = 5\n"
    "    umap_n_neighbors_embeddings = 5\n"
    "    umap_n_neighbors_keywords = 5")
# Similarity cut for the semantic space: the "semantic" vectors here are TF-IDF
# ones, so SPECTER2's 0.94 would leave the graph empty.
SEMANTIC = "\n[spaces.semantic]\nthreshold = 0.08\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure(root: Path, extra: str = "", *, lexical: str = "") -> None:
    text = textwrap.dedent(CONFIG) + SEMANTIC + textwrap.dedent(extra)
    if lexical:
        text = text.replace("[spaces.lexical]\n", f"[spaces.lexical]\n{lexical}\n")
    (root / "corpus.toml").write_text(text, encoding="utf-8")


def record(root: Path) -> dict:
    return json.loads(derived(root, RECORD).read_text(encoding="utf-8"))


def header(root: Path) -> list[str]:
    return list(read_csv(derived(root, TABLE))[0])


@pytest.fixture(scope="session")
def _built(tmp_path_factory):
    """Ingest → lexical array → semantic index, a semantic array with its own
    build record, and a keywords table — everything `all` reads."""
    root = make_corpus(tmp_path_factory.mktemp("analysis") / "corpus",
                       connected_rows(), config=CONFIG, annotations=False)
    configure(root)
    run("csv2csv.py", cwd=root)
    run("embed_tfidf.py", cwd=root)
    run("embed_specter2.py", "--index-only", cwd=root)
    shutil.copy(derived(root, "Mini_lexical_embeddings.npy"),
                derived(root, "Mini_semantic_embeddings.npy"))
    rec = json.loads(derived(root, "Mini_lexical_embeddings.record.json").read_text())
    rec["artifact"] = "semantic_embeddings"
    rec["array"] = "Mini_semantic_embeddings.npy"
    derived(root, "Mini_semantic_embeddings.record.json").write_text(json.dumps(rec))
    corpus = read_csv(derived(root, "Mini.csv"))
    write_csv(derived(root, "Mini_keywords.csv"),
              [{ID: row[ID], "keywords": ";".join(row["abstract"].split()[:4])}
               for row in corpus])
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=root)
    return root


@pytest.fixture
def corpus(_built, tmp_path):
    return Path(shutil.copytree(_built, tmp_path / "corpus"))


def snapshot(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((root / "derived").iterdir())
            if p.is_file()}


# ── Disabled ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("script,args", [
    ("cluster_papers.py", ("--method", "tfidf")),
    ("cluster_papers.py", ("--method", "louvain_tfidf")),
    ("topic_model.py", ("--tfidf",)),
])
def test_disabled_space_by_name_is_refused_writing_nothing(corpus, script, args):
    configure(corpus, lexical="enabled = false")
    before = snapshot(corpus)
    result = run(script, *args, cwd=corpus, expect=2)
    assert "[spaces.lexical].enabled" in result.stderr
    assert snapshot(corpus) == before


def test_disabled_space_under_all_drops_its_columns_and_runs_the_rest(corpus):
    configure(corpus, lexical="enabled = false")
    result = run("cluster_papers.py", cwd=corpus)
    assert "tfidf skipped: [spaces.lexical].enabled = false" in result.stdout
    assert "louvain_tfidf skipped: [spaces.lexical].enabled = false" in result.stdout
    cols = header(corpus)
    assert "cluster_tfidf" not in cols and "cluster_louvain_tfidf" not in cols
    for col in ("cluster_embeddings", "cluster_keywords",
                "cluster_louvain_embeddings", "cluster_louvain_keywords"):
        assert col in cols, col
    assert set(record(corpus)["columns"]) == {
        "cluster_embeddings", "cluster_keywords",
        "cluster_louvain_embeddings", "cluster_louvain_keywords"}


def test_disabled_space_stale_column_is_dropped_by_another_method(corpus):
    """The column louvain_tfidf left behind cannot outlive its space."""
    assert "cluster_louvain_tfidf" in header(corpus)
    configure(corpus, lexical="enabled = false")
    result = run("cluster_papers.py", "--method", "louvain_embeddings", cwd=corpus)
    assert "dropped the stale cluster_louvain_tfidf column: " \
           "[spaces.lexical].enabled = false" in result.stdout
    assert "cluster_louvain_tfidf" not in header(corpus)
    assert set(record(corpus)["columns"]) == {"cluster_louvain_embeddings"}


# ── Unbuilt ──────────────────────────────────────────────────────────────────

def test_unbuilt_space_under_all_is_skipped_naming_the_build_step(corpus):
    result = run("cluster_papers.py", cwd=corpus)
    assert "embeddings_ft skipped: [spaces.finetuned] has no array" in result.stdout
    assert "embed_specter2.py --finetuned" in result.stdout
    cols = header(corpus)
    assert not any(c.endswith("_ft") for c in cols)
    assert {"cluster_tfidf", "cluster_louvain_tfidf", "cluster_embeddings"} <= set(cols)
    assert "cluster_stance" not in cols      # annotation off: skipped too


@pytest.mark.parametrize("script,args", [
    ("cluster_papers.py", ("--method", "embeddings_ft")),
    ("cluster_papers.py", ("--method", "louvain_embeddings_ft")),
    ("topic_model.py", ("--ft",)),
])
def test_unbuilt_space_by_name_is_refused_naming_the_build_step(corpus, script, args):
    before = snapshot(corpus)
    result = run(script, *args, cwd=corpus, expect=2)
    assert "[spaces.finetuned] has no array" in result.stderr
    assert "embed_specter2.py --finetuned" in result.stderr
    assert snapshot(corpus) == before


# ── Diverged ─────────────────────────────────────────────────────────────────

def swap_record_ids(root: Path, name: str) -> None:
    path = derived(root, name)
    rec = json.loads(path.read_text())
    ids = rec["paper_ids"]
    ids[0], ids[1] = ids[1], ids[0]
    path.write_text(json.dumps(rec))


@pytest.mark.parametrize("args", [("--method", "louvain_embeddings"), ()])
def test_diverged_array_is_refused_before_any_fit(corpus, args):
    swap_record_ids(corpus, "Mini_semantic_embeddings.record.json")
    before = snapshot(corpus)
    result = run("cluster_papers.py", *args, cwd=corpus, expect=2)
    assert "order differs" in result.stderr
    assert "Mini_semantic_embeddings.npy" in result.stderr
    assert "UMAP reduction" not in result.stdout
    assert "Louvain (" not in result.stdout
    assert "HDBSCAN" not in result.stdout
    assert snapshot(corpus) == before


def test_array_without_a_build_record_is_refused(corpus):
    derived(corpus, "Mini_semantic_embeddings.record.json").unlink()
    before = snapshot(corpus)
    result = run("cluster_papers.py", "--method", "embeddings", cwd=corpus, expect=2)
    assert "no build record" in result.stderr
    assert snapshot(corpus) == before


def test_topics_refuse_a_diverged_array(corpus):
    swap_record_ids(corpus, "Mini_lexical_embeddings.record.json")
    before = snapshot(corpus)
    result = run("topic_model.py", "--tfidf", cwd=corpus, expect=2)
    assert "order differs" in result.stderr
    assert snapshot(corpus) == before


def test_space_method_needs_verified_identifiers(corpus):
    """Only the keyword methods may fall back to row order."""
    table = derived(corpus, TABLE)
    rows = read_csv(table)
    fields = [f for f in rows[0] if f != ID]
    write_csv(table, [{f: r[f] for f in fields} for r in rows], fields)
    index = derived(corpus, "Mini_semantic_index.csv")
    rows = read_csv(index)
    fields = [f for f in rows[0] if f != ID]
    write_csv(index, [{f: r[f] for f in fields} for r in rows], fields)
    result = run("cluster_papers.py", "--method", "louvain_tfidf", cwd=corpus,
                 expect=2)
    assert "no verified paper_id" in result.stderr
    run("cluster_papers.py", "--method", "louvain_keywords", cwd=corpus)


# ── Provenance ───────────────────────────────────────────────────────────────

def test_record_names_space_method_params_and_input(corpus):
    rec = record(corpus)
    assert rec["format"] == analysis_record.RECORD_FORMAT
    assert rec["table"].endswith(TABLE)
    entry = rec["columns"]["cluster_louvain_tfidf"]
    assert entry["space"] == "lexical"
    assert entry["method"] == "louvain"
    assert entry["params"] == {"strategy": "threshold", "threshold": 0.08, "seed": 42}
    assert entry["input"].endswith("Mini_lexical_embeddings.npy")
    assert entry["input_sha256"] == sha256(derived(corpus, "Mini_lexical_embeddings.npy"))
    assert entry["written_by"] == "cluster_papers.py"
    assert entry["written_at"]


def test_record_follows_the_configured_strategy(corpus):
    configure(corpus, lexical='strategy = "knn"\nknn_k = 3')
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=corpus)
    params = record(corpus)["columns"]["cluster_louvain_tfidf"]["params"]
    assert params == {"strategy": "knn", "knn_k": 3, "seed": 42}


def test_record_keeps_earlier_entries_and_records_keyword_inputs(corpus):
    first = record(corpus)["columns"]["cluster_louvain_tfidf"]
    run("cluster_papers.py", "--method", "louvain_keywords", cwd=corpus)
    cols = record(corpus)["columns"]
    assert cols["cluster_louvain_tfidf"] == first
    kw = cols["cluster_louvain_keywords"]
    assert kw["space"] is None and kw["method"] == "louvain"
    assert kw["input"].endswith("Mini_keywords.csv")
    assert kw["input_sha256"] == sha256(derived(corpus, "Mini_keywords.csv"))
    assert kw["params"] == {"min_shared_keywords": 2, "seed": 42}


def test_record_prunes_entries_for_vanished_columns(corpus):
    run("topic_model.py", "--tfidf", cwd=corpus)
    assert "cluster_topic_tfidf" in record(corpus)["columns"]
    # `all` starts from the index, so the topic column goes — and its entry.
    run("cluster_papers.py", cwd=corpus)
    assert "cluster_topic_tfidf" not in header(corpus)
    cols = record(corpus)["columns"]
    assert "cluster_topic_tfidf" not in cols
    assert set(cols) == {c for c in header(corpus) if c.startswith("cluster_")}
    for col, entry in cols.items():
        assert entry["method"] == analysis_record.METHODS[col].method
        assert entry["space"] == analysis_record.METHODS[col].space


# ── Topics ───────────────────────────────────────────────────────────────────

def topics_by_id(root: Path) -> dict[str, str]:
    return {r[ID]: r["cluster_topic_tfidf"] for r in read_csv(derived(root, TABLE))}


def test_topics_record_the_labels_file(corpus):
    run("topic_model.py", "--tfidf", cwd=corpus)
    entry = record(corpus)["columns"]["cluster_topic_tfidf"]
    assert entry["space"] == "lexical" and entry["method"] == "bertopic"
    assert entry["labels"].endswith("Mini_topic_labels_lexical.json")
    assert entry["input_sha256"] == sha256(derived(corpus, "Mini_lexical_embeddings.npy"))
    labels = json.loads(derived(corpus, "Mini_topic_labels_lexical.json").read_text())
    assert all(isinstance(v, str) for v in labels.values())   # {id: label}
    assert any(int(t) >= 0 for t in topics_by_id(corpus).values())


def test_topic_documents_are_joined_by_paper_id(corpus, tmp_path):
    """Reversing the canonical table's rows cannot move an abstract onto
    another paper's vector: the documents follow the clusters table's ids."""
    other = Path(shutil.copytree(corpus, tmp_path / "reversed"))
    canonical = derived(other, "Mini.csv")
    rows = read_csv(canonical)
    write_csv(canonical, list(reversed(rows)), list(rows[0]))
    run("topic_model.py", "--tfidf", cwd=corpus)
    run("topic_model.py", "--tfidf", cwd=other)
    assert topics_by_id(corpus) == topics_by_id(other)
    assert derived(corpus, "Mini_topic_labels_lexical.json").read_text() == \
        derived(other, "Mini_topic_labels_lexical.json").read_text()


def test_topics_refuse_a_paper_missing_from_the_canonical_table(corpus):
    canonical = derived(corpus, "Mini.csv")
    rows = read_csv(canonical)
    write_csv(canonical, rows[1:], list(rows[0]))
    before = snapshot(corpus)
    result = run("topic_model.py", "--tfidf", cwd=corpus, expect=2)
    assert "not in" in result.stderr and rows[0][ID] in result.stderr
    assert snapshot(corpus) == before


# ── Paper pages ──────────────────────────────────────────────────────────────

def test_pages_list_lexical_columns(corpus):
    run("topic_model.py", "--tfidf", cwd=corpus)
    run("export_paper_pages.py", cwd=corpus)
    key = read_csv(derived(corpus, TABLE))[0][ID]
    page = page_for(corpus, key)
    assert "<td>Louvain / TF-IDF</td>" in page
    assert "<td>BERTopic (TF-IDF)</td>" in page
    labels = json.loads(derived(corpus, "Mini_topic_labels_lexical.json").read_text())
    topic = topics_by_id(corpus)[key]
    if int(topic) >= 0:
        assert f"T{topic}: {labels[topic]}" in page


def test_pages_omit_a_disabled_space(corpus):
    run("cluster_papers.py", "--method", "louvain_embeddings", cwd=corpus)
    # The table still carries the lexical column: pages must not show it.
    configure(corpus, lexical="enabled = false")
    run("export_paper_pages.py", cwd=corpus)
    page = page_for(corpus, read_csv(derived(corpus, TABLE))[0][ID])
    assert "cluster_louvain_tfidf" in header(corpus)
    assert "TF-IDF" not in page
    assert "<td>Louvain / embeddings</td>" in page
    assert "Stance (HDBSCAN)" not in page


# ── Review follow-ups ────────────────────────────────────────────────────────

def test_topic_model_drops_a_disabled_spaces_stale_column(corpus):
    assert "cluster_louvain_tfidf" in header(corpus)
    configure(corpus, lexical="enabled = false")
    result = run("topic_model.py", cwd=corpus)
    assert "dropped the stale cluster_louvain_tfidf column" in result.stdout
    assert "cluster_louvain_tfidf" not in header(corpus)
    assert "cluster_louvain_tfidf" not in record(corpus)["columns"]
    assert "cluster_topic" in record(corpus)["columns"]


def test_umap_neighbours_are_recorded_per_space(corpus):
    text = (corpus / "corpus.toml").read_text(encoding="utf-8")
    text = text.replace("umap_n_neighbors_lexical = 5",
                        "umap_n_neighbors_lexical = 6").replace(
                        "umap_n_neighbors_embeddings = 5",
                        "umap_n_neighbors_embeddings = 4")
    (corpus / "corpus.toml").write_text(text, encoding="utf-8")
    run("cluster_papers.py", "--method", "tfidf", cwd=corpus)
    run("cluster_papers.py", "--method", "embeddings", cwd=corpus)
    cols = record(corpus)["columns"]
    assert cols["cluster_tfidf"]["params"]["umap_n_neighbors"] == 6
    assert cols["cluster_embeddings"]["params"]["umap_n_neighbors"] == 4
    assert cols["cluster_tfidf"]["params"]["hdbscan_metric"] == "euclidean"


def test_a_corrupt_record_is_replaced_by_a_valid_one(corpus):
    derived(corpus, RECORD).write_text("{not json", encoding="utf-8")
    result = run("cluster_papers.py", "--method", "louvain_tfidf", cwd=corpus)
    assert "is unreadable" in result.stdout
    rec = record(corpus)
    assert rec["format"] == analysis_record.RECORD_FORMAT
    assert set(rec["columns"]) == {"cluster_louvain_tfidf"}


def test_all_without_identifiers_skips_an_unbuilt_space_before_refusing(corpus):
    """Unbuilt is reported as a skip even when the table has no identifiers;
    the refusal comes from a built space."""
    # Both indexes: with semantic off the lexical index is the authority.
    for name in (TABLE, "Mini_semantic_index.csv", "Mini_lexical_index.csv"):
        path = derived(corpus, name)
        rows = read_csv(path)
        fields = [f for f in rows[0] if f != ID]
        write_csv(path, [{f: r[f] for f in fields} for r in rows], fields)
    # semantic off, so the first space reached is the unbuilt fine-tuned one
    toml = corpus / "corpus.toml"
    toml.write_text(toml.read_text(encoding="utf-8").replace(
        "[spaces.semantic]\n", "[spaces.semantic]\nenabled = false\n"),
        encoding="utf-8")
    result = run("cluster_papers.py", cwd=corpus, expect=2)
    assert "embeddings_ft skipped: [spaces.finetuned] has no array" in result.stdout
    assert "only the keyword methods fall back to row order" in result.stdout
    assert "no verified paper_id" in result.stderr
