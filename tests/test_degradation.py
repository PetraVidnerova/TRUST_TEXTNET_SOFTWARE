"""
Tests for graceful degradation of the core path (story 9, CAP-13).

One test per row of the story's I/O matrix, on the synthetic 24-paper corpus of
`test_analysis.py`, with no network: every stage runs as a subprocess under
`HF_HUB_OFFLINE=1`, with no OpenAlex key in its environment, and nothing loads
a model — the one row about a model monkeypatches the loader instead.

  * offline, lexical only  → csv2csv → embed_tfidf → cluster_papers all →
                             topic_model --tfidf → export_html →
                             export_paper_pages all exit 0; graph, pages,
                             lexical cluster columns and topic labels written;
                             every skipped method and mode named with its reason
  * semantic not built     → as above; the semantic modes omitted with
                             "build it with embed_specter2.py"
  * model not cached       → embed_specter2.py refuses naming the model and
                             HF_HUB_OFFLINE, writing no index and no array
  * no keywords            → `all` skips both keyword methods with a reason and
                             writes the rest; by name they are refused
  * diverged array         → the viewer omits that mode with the guard's reason
  * no space at all        → the analysis and export stages refuse naming the
                             embed steps; nothing written
  * missing upstream       → no clusters table / references CSV / corpus CSV
                             is refused naming the producing script

Run with:
    uv run python3 -m pytest test_degradation.py
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from launch import command
from corpus_network import paper_identity
from test_analysis import CONFIG
from test_identity import (REPO_ROOT, connected_rows, copy_lexical_as_semantic,
                           derived, make_corpus, read_csv, write_csv)

ID = paper_identity.ID_COLUMN
TABLE = "Mini_clusters.csv"
# Offline, and without a credential of any kind.
OFFLINE_ENV = {**{k: v for k, v in os.environ.items()
                  if not k.startswith("OPENALEX")},
               "HF_HUB_OFFLINE": "1"}
SEMANTIC_OFF = "\n[spaces.semantic]\nenabled = false\n"


def run(script: str, *args, cwd: Path, expect: int = 0):
    result = subprocess.run([*command(script), *args],
                            cwd=cwd, capture_output=True, text=True,
                            env=OFFLINE_ENV)
    assert result.returncode == expect, (
        f"{script} exited {result.returncode}, expected {expect}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}")
    return result


def configure(root: Path, extra: str = "") -> None:
    (root / "corpus.toml").write_text(textwrap.dedent(CONFIG) + extra,
                                      encoding="utf-8")


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


def js_const(html: str, name: str):
    match = re.search(r"const %s\s+= (.*?);\s*(?://|$)" % name, html, re.M)
    assert match, f"graph.html carries no {name}"
    return json.loads(match.group(1))


@pytest.fixture(scope="session")
def _ingested(tmp_path_factory):
    """Ingest only: the canonical corpus, no space, no keyphrases."""
    root = make_corpus(tmp_path_factory.mktemp("degradation") / "corpus",
                       connected_rows(), config=CONFIG, annotations=False)
    configure(root)
    result = run("csv2csv.py", cwd=root)
    # Which source was read, and that the abstract backfill was not used.
    assert "Reading export.csv" in result.stdout
    assert "abstract backfill not used" in result.stdout
    return root


@pytest.fixture(scope="session")
def _lexical(_ingested, tmp_path_factory):
    """Ingest → lexical array: the only space a model-free corpus has."""
    root = Path(shutil.copytree(_ingested,
                                tmp_path_factory.mktemp("lexical") / "corpus"))
    run("embed_tfidf.py", cwd=root)
    return root


@pytest.fixture
def ingested(_ingested, tmp_path):
    return Path(shutil.copytree(_ingested, tmp_path / "corpus"))


@pytest.fixture
def lexical(_lexical, tmp_path):
    return Path(shutil.copytree(_lexical, tmp_path / "corpus"))


def core_path(root: Path) -> dict[str, str]:
    """The core stages after the lexical embedding; each must exit 0."""
    return {script: run(script, *args, cwd=root).stdout
            for script, args in [("cluster_papers.py", ()),
                                 ("topic_model.py", ("--tfidf",)),
                                 ("export_html.py", ()),
                                 ("export_paper_pages.py", ())]}


def assert_lexical_outputs(root: Path) -> str:
    """Graph, pages, lexical cluster columns and topic labels; returns the graph."""
    columns = list(read_csv(derived(root, TABLE))[0])
    for column in ("cluster_tfidf", "cluster_louvain_tfidf", "cluster_topic_tfidf"):
        assert column in columns
    assert not [c for c in columns if c.startswith("cluster_") and
                c not in ("cluster_tfidf", "cluster_louvain_tfidf",
                          "cluster_topic_tfidf")], columns
    labels = json.loads(derived(root, "Mini_topic_labels_lexical.json").read_text())
    assert labels
    keys = {row["Key"] for row in connected_rows()}
    assert {p.name for p in derived(root, "papers").iterdir()} == \
        {f"{k}.html" for k in keys}
    # Pages carry the abstract joined on paper_id.
    corpus = {row[ID]: row["abstract"] for row in read_csv(derived(root, "Mini.csv"))}
    for pid, abstract in corpus.items():
        page = (derived(root, "papers") / f"{pid}.html").read_text(encoding="utf-8")
        assert f"<p>{abstract}</p>" in page
    return derived(root, "graph.html").read_text(encoding="utf-8")


# ── Offline, lexical only ────────────────────────────────────────────────────

def test_offline_lexical_only_core_path_completes_stating_every_skip(lexical):
    configure(lexical, SEMANTIC_OFF)
    out = core_path(lexical)
    html = assert_lexical_outputs(lexical)

    clustering = out["cluster_papers.py"]
    for name in ("embeddings", "louvain_embeddings"):
        assert (f"cluster_papers.py: {name} skipped: "
                "[spaces.semantic].enabled = false.") in clustering
    for name in ("embeddings_ft", "louvain_embeddings_ft"):
        assert (f"cluster_papers.py: {name} skipped: [spaces.finetuned] has no "
                "array") in clustering
    for name in ("keywords", "louvain_keywords"):
        assert (f"cluster_papers.py: {name} skipped: no keyphrases") in clustering
    assert ("cluster_papers.py: stance clustering skipped: annotation is off"
            in clustering)

    # The viewer is built from the lexical space alone: its index, its layout
    # and its opening mode; every other mode is named with its reason.
    assert "Layout space: lexical" in out["export_html.py"]
    pools = js_const(html, "POOLS")
    assert list(pools) == ["tfidf"] and pools["tfidf"]["edges"]
    notes = js_const(html, "MODE_NOTES")
    assert notes["sim"] == "[spaces.semantic].enabled = false"
    assert "finetune_specter2.py" in notes["sim_ft"]
    assert "extract_keywords.py" in notes["kw"]
    assert "compute_coupling.py" in notes["cp"]
    for reason in notes.values():
        assert f"omitted — {reason}" in out["export_html.py"]
    assert not derived(lexical, "Mini_semantic_index.csv").exists()
    assert not derived(lexical, "Mini_semantic_embeddings.npy").exists()


def test_the_index_authority_falls_back_to_the_lexical_index(lexical):
    from corpus_network import corpus_config
    configure(lexical, SEMANTIC_OFF)
    cfg = corpus_config.load_config(lexical / "corpus.toml")
    assert paper_identity.index_authority(cfg) == (
        "lexical", str(derived(lexical, "Mini_lexical_index.csv")))


# ── Semantic enabled but not built ───────────────────────────────────────────

def test_semantic_not_built_omits_its_modes_naming_the_build_step(lexical):
    out = core_path(lexical)
    html = assert_lexical_outputs(lexical)
    assert ("cluster_papers.py: embeddings skipped: [spaces.semantic] has no "
            "array") in out["cluster_papers.py"]
    assert "build it with embed_specter2.py" in out["cluster_papers.py"]
    notes = js_const(html, "MODE_NOTES")
    assert "build it with embed_specter2.py" in notes["sim"]
    assert "sim" not in js_const(html, "POOLS")


# ── Model not cached ─────────────────────────────────────────────────────────

def import_embedder(root: Path, monkeypatch, *args: str):
    """embed_specter2 imported fresh in ``root``, offline, with ``args``."""
    monkeypatch.chdir(root)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "argv", ["embed_specter2.py", *args])
    monkeypatch.delitem(sys.modules, "corpus_network.embed_specter2", raising=False)
    embed = importlib.import_module("corpus_network.embed_specter2")
    # Imported under this test's cwd and argv: never let it outlive the test.
    monkeypatch.setitem(sys.modules, "corpus_network.embed_specter2", embed)
    return embed


def refused(main, capsys) -> str:
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    return capsys.readouterr().err


def test_a_model_that_cannot_be_loaded_is_refused_writing_nothing(
        ingested, monkeypatch, capsys):
    embed = import_embedder(ingested, monkeypatch)

    def not_cached():
        raise OSError(f"We couldn't connect to 'https://huggingface.co' to load "
                      f"the files, and couldn't find them in the cached files "
                      f"for {embed.BASE_MODEL}.")
    monkeypatch.setattr(embed, "_load_base", not_cached)
    before = snapshot(ingested)
    err = refused(embed.main, capsys)
    assert repr(embed.BASE_MODEL) in err
    assert "HF_HUB_OFFLINE=1 is set" in err
    assert "no other model was tried" in err
    assert snapshot(ingested) == before


class _Stub:
    """A base model that loads, whose adapter does not."""
    sep_token = "[SEP]"

    def load_adapter(self, *args, **kwargs):
        raise OSError("couldn't find the adapter in the cached files")


@pytest.mark.parametrize("finetuned", [False, True])
def test_an_adapter_that_cannot_be_loaded_is_refused_writing_nothing(
        ingested, monkeypatch, capsys, finetuned):
    (ingested / "derived" / "adapter").mkdir()
    configure(ingested, '\n[artifacts]\nadapter_dir = "adapter"\n')
    embed = import_embedder(ingested, monkeypatch,
                            *(["--finetuned"] if finetuned else []))
    monkeypatch.setattr(embed, "_load_base", lambda: (_Stub(), _Stub()))
    before = snapshot(ingested)
    err = refused(embed.main, capsys)
    if finetuned:
        # A local directory: no cache or download advice, just what is wrong.
        assert "[artifacts].adapter_dir" in err
        assert "unreadable or incomplete" in err
        assert "HF_HUB_OFFLINE" not in err
    else:
        assert repr(embed.ADAPTER) in err and "[spaces.semantic].adapter" in err
        assert "HF_HUB_OFFLINE=1 is set" in err
    assert snapshot(ingested) == before


def test_finetuned_without_an_adapter_directory_is_refused(ingested):
    before = snapshot(ingested)
    result = run("embed_specter2.py", "--finetuned", cwd=ingested, expect=2)
    assert "adapter_dir" in result.stderr and "finetune_specter2.py" in result.stderr
    assert snapshot(ingested) == before


def test_a_keyphrase_model_that_cannot_be_loaded_is_refused(
        ingested, monkeypatch, capsys):
    monkeypatch.chdir(ingested)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sys, "argv", ["extract_keywords.py"])
    monkeypatch.delitem(sys.modules, "corpus_network.extract_keywords", raising=False)
    kw = importlib.import_module("corpus_network.extract_keywords")
    monkeypatch.setitem(sys.modules, "corpus_network.extract_keywords", kw)

    def not_cached(*args, **kwargs):
        raise OSError("couldn't find them in the cached files")
    monkeypatch.setattr(kw, "pipeline", not_cached)
    before = snapshot(ingested)
    err = refused(kw.main, capsys)
    assert "[keyphrases].model" in err and "HF_HUB_OFFLINE=1 is set" in err
    assert not derived(ingested, "Mini_keywords.csv").exists()
    assert snapshot(ingested) == before


# ── No keywords ──────────────────────────────────────────────────────────────

def test_no_keywords_all_skips_the_keyword_methods_and_writes_the_rest(lexical):
    result = run("cluster_papers.py", cwd=lexical)
    for name in ("keywords", "louvain_keywords"):
        assert (f"cluster_papers.py: {name} skipped: no keyphrases: "
                f"{Path('derived') / 'Mini_keywords.csv'} does not exist "
                "(run extract_keywords.py).") in result.stdout
    columns = list(read_csv(derived(lexical, TABLE))[0])
    assert "cluster_tfidf" in columns and "cluster_louvain_tfidf" in columns
    assert "cluster_keywords" not in columns


@pytest.mark.parametrize("method", ["keywords", "louvain_keywords"])
def test_no_keywords_by_name_is_refused(lexical, method):
    before = snapshot(lexical)
    result = run("cluster_papers.py", "--method", method, cwd=lexical, expect=2)
    assert "extract_keywords.py" in result.stderr
    assert snapshot(lexical) == before


# ── Diverged array ───────────────────────────────────────────────────────────

@pytest.mark.parametrize("space,mode", [("finetuned", "sim_ft"),
                                         ("lexical", "tfidf")])
def test_a_diverged_array_omits_its_mode_with_the_guards_reason(
        lexical, space, mode):
    # The "semantic" vectors are TF-IDF ones: a viewer_min they can clear.
    configure(lexical, "\n[spaces.semantic]\nviewer_min = 0.02\n")
    run("embed_specter2.py", "--index-only", cwd=lexical)
    copy_lexical_as_semantic(lexical)
    record = json.loads(derived(lexical, "Mini_lexical_embeddings.record.json").read_text())
    ids = list(reversed(record["paper_ids"]))       # same papers, other order
    if space == "finetuned":
        shutil.copy(derived(lexical, "Mini_lexical_embeddings.npy"),
                    derived(lexical, "Mini_finetuned_embeddings.npy"))
        record["artifact"] = "finetuned_embeddings"
        record["array"] = "Mini_finetuned_embeddings.npy"
        name = "Mini_finetuned_embeddings.record.json"
    else:
        name = "Mini_lexical_embeddings.record.json"
    record["paper_ids"] = ids
    derived(lexical, name).write_text(json.dumps(record))

    result = run("export_html.py", cwd=lexical)
    html = derived(lexical, "graph.html").read_text(encoding="utf-8")
    note = js_const(html, "MODE_NOTES")[mode]
    assert f"the {space} array" in note and "is not aligned with" in note
    assert "order differs at row 0" in note
    assert f"omitted — {note}" in result.stdout
    pools = js_const(html, "POOLS")
    assert mode not in pools and pools["sim"]["edges"]
    assert "Layout space: semantic" in result.stdout


# ── No space at all ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("script,args", [("cluster_papers.py", ()),
                                         ("topic_model.py", ("--tfidf",)),
                                         ("export_html.py", ())])
def test_no_space_at_all_is_refused_naming_the_embed_steps(ingested, script, args):
    before = snapshot(ingested)
    result = run(script, *args, cwd=ingested, expect=2)
    assert "no representation space is built" in result.stderr
    assert "embed_tfidf.py" in result.stderr and "embed_specter2.py" in result.stderr
    assert snapshot(ingested) == before


# ── Missing upstream ─────────────────────────────────────────────────────────

def _no_clusters(root: Path) -> None:
    derived(root, TABLE).unlink(missing_ok=True)


def _no_canonical(root: Path) -> None:
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=root)
    derived(root, "Mini.csv").unlink()


def _no_references(root: Path) -> None:
    rows = read_csv(derived(root, "Mini.csv"))
    write_csv(derived(root, "Mini_openalex.csv"),
              [{**row, "openalex_id": f"https://openalex.org/W{i}",
                "match_method": "doi"} for i, row in enumerate(rows)])


def _no_corpus(root: Path) -> None:
    derived(root, "Mini.csv").unlink()


@pytest.mark.parametrize("script,prepare,producer", [
    ("export_paper_pages.py", _no_clusters, "cluster_papers.py"),
    ("export_paper_pages.py", _no_canonical, "csv2csv.py"),
    ("topic_model.py", _no_canonical, "csv2csv.py"),
    ("compute_coupling.py", _no_references, "fetch_references.py"),
    ("compute_coupling.py", _no_corpus, "csv2csv.py"),
    ("extract_keywords.py", _no_corpus, "csv2csv.py"),
    ("embed_tfidf.py", _no_corpus, "csv2csv.py"),
])
def test_a_missing_upstream_input_is_refused_naming_its_producer(
        lexical, script, prepare, producer):
    prepare(lexical)
    before = snapshot(lexical)
    args = ("--tfidf",) if script == "topic_model.py" else ()
    result = run(script, *args, cwd=lexical, expect=2)
    assert producer in result.stderr
    assert "Traceback" not in result.stderr
    assert snapshot(lexical) == before


def add_finetuned(root: Path) -> None:
    """The lexical array standing in for a fine-tuned one, with its record."""
    shutil.copy(derived(root, "Mini_lexical_embeddings.npy"),
                derived(root, "Mini_finetuned_embeddings.npy"))
    record = json.loads(derived(root, "Mini_lexical_embeddings.record.json").read_text())
    record["artifact"] = "finetuned_embeddings"
    record["array"] = "Mini_finetuned_embeddings.npy"
    derived(root, "Mini_finetuned_embeddings.record.json").write_text(
        json.dumps(record))


def test_without_the_semantic_space_the_fine_tuned_one_is_the_default_mode(lexical):
    """Layout and opening mode: semantic, then fine-tuned, then lexical."""
    configure(lexical, SEMANTIC_OFF + "viewer_min = 0.02\n")
    add_finetuned(lexical)

    result = run("export_html.py", cwd=lexical)
    html = derived(lexical, "graph.html").read_text(encoding="utf-8")
    pools = js_const(html, "POOLS")
    # The page opens on "sim" whenever there is one: here it is the fine-tuned pool.
    assert list(pools)[0] == "sim" and "fine-tuned" in pools["sim"]["label"]
    assert "sim_ft" not in pools and pools["tfidf"]["edges"]
    notes = js_const(html, "MODE_NOTES")
    assert notes["semantic"].startswith("[spaces.semantic].enabled = false")
    assert "sim" not in notes and "sim_ft" not in notes
    assert "Layout space: finetuned" in result.stdout


# ── Index present, no array anywhere ─────────────────────────────────────────

@pytest.mark.parametrize("script,message", [
    ("cluster_papers.py", "no clustering method can run"),
    ("export_html.py", "no representation space can be drawn"),
])
def test_an_index_without_any_array_is_refused(ingested, script, message):
    run("embed_tfidf.py", "--index-only", cwd=ingested)
    assert derived(ingested, "Mini_lexical_index.csv").exists()
    before = snapshot(ingested)
    result = run(script, cwd=ingested, expect=2)
    assert message in result.stderr
    assert "embed_tfidf.py" in result.stderr
    assert snapshot(ingested) == before


# ── Layout above the gate, from the first available space ────────────────────

LAYOUT_GATE = "\n[viewer]\nlayout_min_nodes = 24\nlayout_n_neighbors = 5\n"


@pytest.mark.parametrize("finetuned", [False, True])
def test_above_the_gate_the_layout_comes_from_the_first_available_space(
        lexical, finetuned):
    from test_viewer_export import _dataset
    configure(lexical, SEMANTIC_OFF + LAYOUT_GATE)
    if finetuned:
        add_finetuned(lexical)
    result = run("export_html.py", cwd=lexical)
    space = "finetuned" if finetuned else "lexical"
    assert f"Layout space: {space}" in result.stdout
    html = derived(lexical, "graph.html").read_text(encoding="utf-8")
    assert js_const(html, "LAYOUT_FROZEN") is True
    nodes = _dataset(html, "nodes")
    assert len(nodes) == 24 and all("x" in n and "y" in n for n in nodes)
    cache = {"finetuned": "Mini_layout_ft.csv", "lexical": "Mini_layout_tfidf.csv"}
    assert derived(lexical, cache[space]).exists()
    assert not derived(lexical, "Mini_layout.csv").exists()
    other = cache["lexical" if finetuned else "finetuned"]
    assert not derived(lexical, other).exists()


# ── Viewer: identity it cannot establish, an unrecorded array ────────────────

def _strip_ids(path: Path) -> None:
    rows = read_csv(path)
    fields = [f for f in rows[0] if f != ID]
    write_csv(path, [{f: r[f] for f in fields} for r in rows], fields)


def test_the_viewer_refuses_an_index_whose_identity_cannot_be_repaired(lexical):
    for name in ("Mini_lexical_index.csv", "Mini.csv"):     # no donor left either
        _strip_ids(derived(lexical, name))
    before = snapshot(lexical)
    result = run("export_html.py", cwd=lexical, expect=2)
    assert "no representation space can be drawn" in result.stderr
    assert "migrate_identity.py" in result.stderr
    assert snapshot(lexical) == before


def test_an_unrecorded_array_omits_its_mode_with_the_guards_reason(lexical):
    configure(lexical, "\n[spaces.semantic]\nviewer_min = 0.02\n")
    run("embed_specter2.py", "--index-only", cwd=lexical)
    copy_lexical_as_semantic(lexical)
    derived(lexical, "Mini_lexical_embeddings.record.json").unlink()
    result = run("export_html.py", cwd=lexical)
    html = derived(lexical, "graph.html").read_text(encoding="utf-8")
    note = js_const(html, "MODE_NOTES")["tfidf"]
    assert "no build record" in note and "is not aligned with" in note
    assert f"omitted — {note}" in result.stdout
    pools = js_const(html, "POOLS")
    assert "tfidf" not in pools and pools["sim"]["edges"]


# ── Empty or id-less corpus tables ───────────────────────────────────────────

@pytest.mark.parametrize("script", ["compute_coupling.py", "extract_keywords.py"])
def test_a_header_only_corpus_is_refused(lexical, script):
    path = derived(lexical, "Mini.csv")
    path.write_text(path.read_text(encoding="utf-8").splitlines()[0] + "\n",
                    encoding="utf-8")
    before = snapshot(lexical)
    result = run(script, cwd=lexical, expect=2)
    assert "holds no papers" in result.stderr
    assert "Traceback" not in result.stderr
    assert snapshot(lexical) == before


def test_pages_refuse_a_canonical_table_without_identifiers(lexical):
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=lexical)
    _strip_ids(derived(lexical, "Mini.csv"))
    before = snapshot(lexical)
    result = run("export_paper_pages.py", cwd=lexical, expect=2)
    assert "migrate_identity.py" in result.stderr
    assert snapshot(lexical) == before
