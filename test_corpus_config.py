"""
Tests for the corpus configuration resolver.

Covers the I/O and edge-case matrix of story 1:

  * no config present          → ARTCON defaults, today's exact filenames
  * config names a corpus      → artifacts under that corpus's output directory
  * malformed config           → refuses, naming the file and the parse error
  * required key missing       → refuses, naming the missing key
  * optional input absent      → resolves a path, reports it absent, no crash
  * contact not configured     → refuses, explaining OpenAlex needs a contact

Run with:
    uv run python3 -m pytest test_corpus_config.py

pytest is required (it is in the dev dependency group, installed by `uv sync`).
"""
import os
import textwrap
from pathlib import Path

import pytest

import corpus_config
from corpus_config import ConfigError, load_config

# The filenames the pipeline used before configuration existed.  If any of these
# changes, an existing ARTCON working tree silently stops finding its data.
LEGACY_ARTCON_ARTIFACTS = {
    "source_with_abstracts": "ArtCon_from_zotero_abstracts.csv",
    "canonical": "ArtCon.csv",
    "openalex": "ArtCon_openalex.csv",
    "keywords": "ArtCon_keywords.csv",
    "clusters": "ArtCon_clusters.csv",
    "references": "ArtCon_references.csv",
    "coupling_npz": "ArtCon_coupling.npz",
    "coupling_csv": "ArtCon_coupling.csv",
    "annotations": "ArtCon_theses.csv",
    "semantic_embeddings": "specter2_embeddings.npy",
    "finetuned_embeddings": "specter2finetuned_embeddings.npy",
    "lexical_embeddings": "tfidf_embeddings.npy",
    "index": "specter2_index.csv",
    "lexical_index": "tfidf_index.csv",
    "topic_labels": "topic_labels.json",
    "topic_labels_ft": "topic_labels_ft.json",
    "topic_labels_lexical": "topic_labels_tfidf.json",
    "adapter_dir": "finnedtuned_model",
    "adapter_out_dir": "specter2_finetuned",
    "graph_html": "graph.html",
    "paper_pages_dir": "papers",
    "viewer_entry": "index.html",
}

MINIMAL_CONFIG = """
[corpus]
name = "Cognition"
output_dir = "out"

[source]
path = "cognition_export.csv"

[source.fields]
key = "ID"
authors = "Authors"
year = "Year"
title = "Document Title"
journal = "Source"
volume = "Volume"
issue = "Issue"
pages = "Page range"
doi = "DOI"
url = "Link"
abstract = "Abstract"
"""


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """An empty working directory with no configuration file in it."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    return tmp_path


def write_config(directory: Path, body: str, name: str = "corpus.toml") -> Path:
    path = directory / name
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


# ── No config present ────────────────────────────────────────────────────────

def test_no_config_uses_artcon_defaults(workdir):
    cfg = load_config(argv=[])
    assert cfg.config_path is None
    assert cfg.name == "ArtCon"
    assert cfg.prefix == "ArtCon"
    assert cfg.source_path == "ArtCon_from_zotero.csv"


def test_no_config_reproduces_every_legacy_filename(workdir):
    cfg = load_config(argv=[])
    resolved = {key: cfg.artifact(key) for key in LEGACY_ARTCON_ARTIFACTS}
    assert resolved == LEGACY_ARTCON_ARTIFACTS


def test_no_config_field_mapping_is_the_zotero_export(workdir):
    cfg = load_config(argv=[])
    assert cfg.field("abstract") == "Abstract Note"
    assert cfg.field("year") == "Publication Year"
    assert cfg.field("doi") == "DOI"
    assert cfg.optional_field("key") == "Key"


def test_every_canonical_field_is_mapped_by_default(workdir):
    cfg = load_config(argv=[])
    for field in corpus_config.CANONICAL_FIELDS:
        assert cfg.field(field)


# ── Config names a corpus ────────────────────────────────────────────────────

def test_configured_corpus_writes_under_its_own_output_dir(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])

    assert cfg.name == "Cognition"
    assert cfg.slug == "cognition"
    assert cfg.artifact("canonical") == os.path.join("out", "Cognition.csv")
    assert cfg.artifact("clusters") == os.path.join("out", "Cognition_clusters.csv")
    # Artifacts whose names are not corpus-derived are still namespaced by the
    # output directory, so two corpora in one tree cannot collide.
    assert cfg.artifact("semantic_embeddings") == os.path.join(
        "out", "specter2_embeddings.npy")
    assert cfg.artifact("index") == os.path.join("out", "specter2_index.csv")


def test_training_never_writes_over_the_adapter_being_read(workdir):
    """finetune_specter2.py writes adapter_out_dir; embed_specter2.py --finetuned
    reads adapter_dir. Collapsing them destroys a trained adapter on the next run."""
    cfg = load_config(argv=[])
    assert cfg.artifact("adapter_dir") != cfg.artifact("adapter_out_dir")
    assert cfg.artifact("adapter_dir") == "finnedtuned_model"
    assert cfg.artifact("adapter_out_dir") == "specter2_finetuned"


def test_configured_corpus_reads_no_artcon_artifact(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])

    paths = [cfg.source_path] + [cfg.artifact(k) for k in LEGACY_ARTCON_ARTIFACTS]
    assert not [p for p in paths if "ArtCon" in p]


def test_field_mapping_drives_ingest(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.field("title") == "Document Title"
    assert cfg.field("url") == "Link"
    assert cfg.optional_field("key") == "ID"


def test_source_with_abstracts_derives_from_the_source_filename(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.artifact("source_with_abstracts") == os.path.join(
        "out", "cognition_export_abstracts.csv")


def test_artifact_override_wins(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [artifacts]
        clusters = "clusters-v2.csv"
        """)
    cfg = load_config(argv=[])
    assert cfg.artifact("clusters") == os.path.join("out", "clusters-v2.csv")


def test_config_is_found_via_explicit_path_and_argv(workdir):
    other = workdir / "elsewhere"
    other.mkdir()
    write_config(other, MINIMAL_CONFIG, name="mine.toml")

    by_path = load_config(other / "mine.toml", argv=[])
    by_argv = load_config(argv=["--config", "elsewhere/mine.toml"])
    by_equals = load_config(argv=["--config=elsewhere/mine.toml"])

    for cfg in (by_path, by_argv, by_equals):
        assert cfg.name == "Cognition"
        # output_dir is relative to the config file, not to the cwd
        assert cfg.artifact("canonical") == os.path.join(
            "elsewhere", "out", "Cognition.csv")


def test_abbreviated_config_flag_is_refused_not_silently_ignored(workdir):
    """The resolver scans argv for the exact flag. If argparse accepted an
    abbreviation the script would run against the defaults without saying so."""
    import argparse
    parser = argparse.ArgumentParser()
    corpus_config.add_config_argument(parser)
    assert parser.allow_abbrev is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--conf", "other.toml"])
    assert parser.parse_args(["--config", "other.toml"]).config == "other.toml"


def test_missing_explicit_config_file_is_an_error(workdir):
    with pytest.raises(ConfigError) as exc:
        load_config(argv=["--config", "nope.toml"])
    assert "nope.toml" in str(exc.value)


def test_unknown_artifact_key_is_an_error(workdir):
    cfg = load_config(argv=[])
    with pytest.raises(ConfigError):
        cfg.artifact("no_such_artifact")


# ── Malformed config ─────────────────────────────────────────────────────────

def test_malformed_toml_names_the_file_and_the_parse_error(workdir):
    path = write_config(workdir, """
        [corpus
        name = "broken"
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    message = str(exc.value)
    assert str(path) in message
    assert "invalid TOML" in message


def test_malformed_toml_writes_nothing(workdir):
    write_config(workdir, "[[[")
    before = sorted(p.name for p in workdir.iterdir())
    with pytest.raises(ConfigError):
        load_config(argv=[])
    assert sorted(p.name for p in workdir.iterdir()) == before


# ── Required key missing ─────────────────────────────────────────────────────

def test_missing_source_path_names_the_key(workdir):
    write_config(workdir, """
        [corpus]
        name = "Cognition"
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    assert "source.path" in str(exc.value)


def test_declared_field_mapping_replaces_rather_than_merges(workdir):
    """A config that maps ten fields and omits the eleventh must be refused —
    silently inheriting the default export's column name would embed titles
    only, with no error."""
    body = "\n".join(line for line in textwrap.dedent(MINIMAL_CONFIG).splitlines()
                     if not line.startswith("abstract"))
    assert "abstract" not in body
    write_config(workdir, body)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    assert "[source.fields].abstract" in str(exc.value)


def test_incomplete_field_mapping_names_the_missing_fields(workdir):
    write_config(workdir, """
        [source]
        path = "export.csv"

        [source.fields]
        title = ""
        abstract = ""
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    message = str(exc.value)
    assert "[source.fields].title" in message
    assert "[source.fields].abstract" in message


def test_require_names_a_missing_key(workdir):
    cfg = load_config(argv=[])
    with pytest.raises(ConfigError) as exc:
        cfg.require("openalex.contact")
    assert "openalex.contact" in str(exc.value)


# ── Optional input absent ────────────────────────────────────────────────────

def test_absent_optional_input_resolves_but_does_not_exist(workdir):
    """The theses/annotation CSV is optional; a consumer's os.path.exists gate
    must see a resolvable path that simply is not there."""
    cfg = load_config(argv=[])
    theses = cfg.artifact("annotations")
    assert theses == "ArtCon_theses.csv"
    assert not os.path.exists(theses)


def test_annotation_sources_are_empty_when_no_files_exist(workdir):
    cfg = load_config(argv=[])
    assert cfg.annotation_sources() == []


def test_annotation_sources_report_only_files_that_exist(workdir):
    (workdir / "gemini_classifications.json").write_text("[]", encoding="utf-8")
    cfg = load_config(argv=[])
    sources = cfg.annotation_sources()
    assert [s["name"] for s in sources] == ["gemini"]
    assert sources[0]["label"] == "Gemini"


def test_annotation_source_picks_the_first_existing_of_its_paths(workdir):
    # Fable declares two candidate filenames; the first present one wins.
    (workdir / "claude_results.jsonl").write_text("", encoding="utf-8")
    cfg = load_config(argv=[])
    fable = [s for s in cfg.annotation_sources() if s["name"] == "fable"]
    assert len(fable) == 1
    assert fable[0]["path"] == "claude_results.jsonl"


def test_annotation_can_be_disabled_entirely(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [annotation]
        sources = []
        """)
    cfg = load_config(argv=[])
    assert cfg.annotation_sources() == []


# ── Contact not configured ───────────────────────────────────────────────────

def test_contact_has_no_baked_in_default(workdir):
    cfg = load_config(argv=[])
    assert cfg.get("openalex.contact") is None
    with pytest.raises(ConfigError) as exc:
        cfg.openalex_contact
    message = str(exc.value)
    assert "contact" in message
    assert "OpenAlex" in message


def test_contact_is_read_from_config(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [openalex]
        contact = "someone@example.org"
        """)
    cfg = load_config(argv=[])
    assert cfg.openalex_contact == "someone@example.org"
    assert "someone@example.org" in cfg.openalex_user_agent()


def test_no_contributor_address_is_baked_into_the_defaults():
    assert "@" not in str(corpus_config.DEFAULTS["openalex"])


# ── Credentials ──────────────────────────────────────────────────────────────

def test_api_key_absent_is_none_not_an_error(workdir):
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key is None


def test_api_key_read_from_the_configured_file(workdir):
    (workdir / "openalex_api_key.txt").write_text("  secret-key \n", encoding="utf-8")
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key == "secret-key"


def test_api_key_env_var_takes_precedence(workdir, monkeypatch):
    (workdir / "openalex_api_key.txt").write_text("from-file", encoding="utf-8")
    monkeypatch.setenv("OPENALEX_API_KEY", "from-env")
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key == "from-env"


def test_no_credential_value_is_stored_in_the_config_defaults():
    openalex = corpus_config.DEFAULTS["openalex"]
    assert set(openalex) >= {"api_key_file", "api_key_env"}
    assert "api_key" not in openalex


# ── Per-space thresholds ─────────────────────────────────────────────────────

def test_lexical_and_semantic_thresholds_are_separate(workdir):
    cfg = load_config(argv=[])
    semantic = float(cfg.get("spaces.semantic.threshold"))
    lexical = float(cfg.get("spaces.lexical.threshold"))
    assert semantic == 0.94
    assert lexical == 0.10
    assert cfg.get("spaces.semantic.viewer_steps") == [0.92, 0.93, 0.94, 0.95,
                                                       0.96, 0.97, 0.98]
    assert cfg.get("spaces.lexical.viewer_steps") == [0.08, 0.10, 0.12, 0.15, 0.20]


def test_overriding_one_key_leaves_its_siblings_alone(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [spaces.lexical]
        threshold = 0.05
        """)
    cfg = load_config(argv=[])
    assert float(cfg.get("spaces.lexical.threshold")) == 0.05
    assert int(cfg.get("spaces.lexical.min_df")) == 2
    assert float(cfg.get("spaces.semantic.threshold")) == 0.94


# ── Provenance ───────────────────────────────────────────────────────────────

def test_resolved_configuration_is_recorded_next_to_the_outputs(workdir):
    import json
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    target = cfg.record_resolved()

    assert target == os.path.join("out", "corpus.resolved.json")
    payload = json.loads(Path(target).read_text(encoding="utf-8"))
    assert payload["corpus"]["name"] == "Cognition"
    assert payload["resolved"]["source"]["path"] == "cognition_export.csv"


# ── Script entry point: refuse loudly, never fall back silently ──────────────

def test_load_or_exit_exits_non_zero_on_a_malformed_config(workdir, capsys):
    """A configuration error must stop the run, not degrade to ARTCON defaults."""
    write_config(workdir, "[corpus\nname = \"broken\"\n")
    with pytest.raises(SystemExit) as exc:
        corpus_config.load_or_exit()
    assert exc.value.code == 2
    assert "configuration error" in capsys.readouterr().err


def test_load_or_exit_returns_defaults_when_there_is_no_config(workdir):
    cfg = corpus_config.load_or_exit()
    assert cfg.config_path is None
    assert cfg.artifact("canonical") == "ArtCon.csv"


def test_fail_exits_non_zero_with_the_reason(workdir, capsys):
    with pytest.raises(SystemExit) as exc:
        corpus_config.fail("OpenAlex needs a contact address")
    assert exc.value.code == 2
    assert "OpenAlex needs a contact address" in capsys.readouterr().err


# ── CORPUS_CONFIG discovery ──────────────────────────────────────────────────

def test_corpus_config_env_var_selects_the_configuration(workdir, monkeypatch):
    elsewhere = workdir / "elsewhere"
    elsewhere.mkdir()
    write_config(elsewhere, MINIMAL_CONFIG, name="mine.toml")
    monkeypatch.setenv(corpus_config.CONFIG_ENV_VAR, str(elsewhere / "mine.toml"))

    cfg = load_config(argv=[])
    assert cfg.name == "Cognition"


def test_explicit_config_flag_beats_the_env_var(workdir, monkeypatch):
    write_config(workdir, MINIMAL_CONFIG, name="from_env.toml")
    write_config(workdir, MINIMAL_CONFIG.replace("Cognition", "Chosen"),
                 name="from_flag.toml")
    monkeypatch.setenv(corpus_config.CONFIG_ENV_VAR, str(workdir / "from_env.toml"))

    assert load_config(argv=["--config", "from_flag.toml"]).name == "Chosen"
    assert load_config(workdir / "from_flag.toml", argv=[]).name == "Chosen"
    assert load_config(argv=[]).name == "Cognition"


if __name__ == "__main__":                                       # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
