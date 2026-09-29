"""
Tests for the corpus configuration resolver.

Covers the I/O and edge-case matrix of story 1:

  * no config present          → refused, naming corpus.toml / --config /
                                 CORPUS_CONFIG; there is no fallback corpus
  * artcon.toml                → resolves exactly what the pre-9b built-in
                                 defaults resolved (frozen snapshot below)
  * neutral corpus             → prefix-namespaced, space-named artifacts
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
import subprocess
import textwrap
from pathlib import Path

import pytest

from launch import load_module
from corpus_network import corpus_config
from corpus_network.corpus_config import ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTCON_DIR = REPO_ROOT / "data" / "artcon"
ARTCON_TOML = ARTCON_DIR / "artcon.toml"

# ── Frozen snapshot: what ARTCON resolved to before story 9b ─────────────────
#
# Taken from load_config("artcon.toml") at the pre-9b baseline, when the
# built-in defaults *were* ARTCON.  The defaults are now corpus-neutral, so
# artcon.toml alone must reproduce every one of these values; if any drifts, an
# existing ARTCON working tree silently stops finding its data.
#
# Every artifact path, resolved from the repository root:
PRE_9B_ARTCON_ARTIFACTS = {'adapter_dir': 'finnedtuned_model',
 'adapter_out_dir': 'specter2_finetuned',
 'annotations': 'ArtCon_theses.csv',
 'canonical': 'ArtCon.csv',
 'clusters': 'ArtCon_clusters.csv',
 'clusters_record': 'ArtCon_clusters.record.json',
 'coupling_csv': 'ArtCon_coupling.csv',
 'coupling_npz': 'ArtCon_coupling.npz',
 'coupling_record': 'ArtCon_coupling.record.json',
 'finetuned_embeddings': 'specter2finetuned_embeddings.npy',
 'finetuned_record': 'specter2finetuned_embeddings.record.json',
 'gexf_finetuned': 'ArtCon_graph_ft.gexf',
 'gexf_lexical': 'ArtCon_graph_tfidf.gexf',
 'gexf_semantic': 'ArtCon_graph.gexf',
 'graph_html': 'graph.html',
 'index': 'specter2_index.csv',
 'keyword_graph_html': 'keyword_graph.html',
 'keywords': 'ArtCon_keywords.csv',
 'layout_finetuned': 'ArtCon_layout_ft.csv',
 'layout_lexical': 'ArtCon_layout_tfidf.csv',
 'layout_semantic': 'ArtCon_layout.csv',
 'lexical_embeddings': 'tfidf_embeddings.npy',
 'lexical_index': 'tfidf_index.csv',
 'lexical_record': 'tfidf_embeddings.record.json',
 'openalex': 'ArtCon_openalex.csv',
 'paper_pages_dir': 'papers',
 'references': 'ArtCon_references.csv',
 'resolved_config': 'corpus.resolved.json',
 'semantic_embeddings': 'specter2_embeddings.npy',
 'semantic_record': 'specter2_embeddings.record.json',
 'source_with_abstracts': 'ArtCon_from_zotero_abstracts.csv',
 'timeline_html': 'timeline.html',
 'topic_labels': 'topic_labels.json',
 'topic_labels_ft': 'topic_labels_ft.json',
 'topic_labels_lexical': 'topic_labels_tfidf.json',
 'viewer_entry': 'index.html'}

# Every resolved setting (the configuration minus its [artifacts] table, which
# is how the paths above are now reached rather than a setting of its own):
PRE_9B_ARTCON_SETTINGS = {'annotation': {'claims': [{'con': 'Currently, artificial consciousness is not '
                                   'possible.',
                            'key': 'current_possibility',
                            'label': 'Currently possible?',
                            'pro': 'Artificial consciousness is currently possible.',
                            'topic': 'whether artificial consciousness is currently '
                                     'possible'},
                           {'con': 'In principle, artificial consciousness is not '
                                   'possible.',
                            'key': 'future_possibility',
                            'label': 'Future possibility?',
                            'pro': 'Artificial consciousness will be possible in the '
                                   'future.',
                            'topic': 'whether artificial consciousness will ever be '
                                     'possible'},
                           {'con': 'Functionalism about consciousness is false.',
                            'key': 'functionalism',
                            'label': 'Functionalism?',
                            'pro': 'Functionalism about consciousness is correct.',
                            'topic': 'whether functionalism about consciousness is '
                                     'correct'},
                           {'con': 'Computational functionalism about consciousness is '
                                   'false.',
                            'key': 'computational_functionalism',
                            'label': 'Computational functionalism?',
                            'pro': 'Computational functionalism about consciousness is '
                                   'correct.',
                            'topic': 'whether computational functionalism about '
                                     'consciousness is correct'},
                           {'con': 'Biology is not necessary for consciousness.',
                            'key': 'biology',
                            'label': 'Biology necessary?',
                            'pro': 'Biology is necessary for consciousness.',
                            'topic': 'whether biology is necessary for consciousness'}],
                'enabled': True,
                'nli_label': 'NLI',
                'nli_model': 'cross-encoder/nli-deberta-v3-large',
                'sources': [{'label': 'Opus',
                             'name': 'claude',
                             'path': 'ArtCon_annotations_claude.jsonl'},
                            {'label': 'Gemini',
                             'name': 'gemini',
                             'path': 'ArtCon_annotations_gemini.jsonl'},
                            {'label': 'Fable',
                             'name': 'fable',
                             'path': 'ArtCon_annotations_fable.jsonl'}]},
 'clustering': {'hdbscan_min_cluster_size': 30,
                'hdbscan_min_samples': 2,
                'hdbscan_stance_min_cluster_size': 15,
                'louvain_min_shared_keywords': 2,
                'louvain_seed': 42,
                'random_state': 42,
                'umap_min_dist': 0.0,
                'umap_n_components': 15,
                'umap_n_neighbors_embeddings': 8,
                'umap_n_neighbors_keywords': 15,
                'umap_n_neighbors_lexical': 15},
 'corpus': {'name': 'ArtCon', 'output_dir': '.', 'prefix': None, 'slug': None},
 'keyphrases': {'batch_size': 16,
                'min_score': 0.5,
                'model': 'ml6team/keyphrase-extraction-kbir-inspec'},
 'openalex': {'api_key_env': 'OPENALEX_API_KEY',
              'api_key_file': 'openalex_api_key.txt',
              'contact': None,
              'max_retries': 6,
              'request_delay': 0.1},
 'source': {'fields': {'abstract': 'Abstract Note',
                       'authors': 'Author',
                       'doi': 'DOI',
                       'issue': 'Issue',
                       'journal': 'Publication Title',
                       'key': 'Key',
                       'pages': 'Pages',
                       'title': 'Title',
                       'url': 'Url',
                       'volume': 'Volume',
                       'year': 'Publication Year'},
            'kind': 'zotero',
            'path': 'ArtCon_from_zotero.csv'},
 'spaces': {'finetuned': {'batch_size': 16,
                          'block': 1024,
                          'enabled': True,
                          'epochs': 3,
                          'knn_k': 15,
                          'learning_rate': 2e-05,
                          'lora_alpha': 32,
                          'lora_dropout': 0.1,
                          'lora_rank': 16,
                          'max_length': 512,
                          'min_coupling': 2,
                          'pool': 'cls',
                          'seed': 42,
                          'strategy': 'threshold',
                          'threshold': 0.94,
                          'viewer_default': 0.93,
                          'viewer_min': 0.92,
                          'viewer_steps': [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]},
            'lexical': {'block': 1024,
                        'enabled': True,
                        'knn_k': 15,
                        'max_features': 20000,
                        'min_df': 2,
                        'ngram_max': 2,
                        'strategy': 'threshold',
                        'threshold': 0.1,
                        'viewer_default': 0.12,
                        'viewer_min': 0.08,
                        'viewer_steps': [0.08, 0.1, 0.12, 0.15, 0.2]},
            'semantic': {'adapter': 'allenai/specter2',
                         'base_model': 'allenai/specter2_base',
                         'batch_size': 16,
                         'block': 1024,
                         'enabled': True,
                         'knn_k': 15,
                         'max_length': 512,
                         'strategy': 'threshold',
                         'threshold': 0.94,
                         'viewer_default': 0.93,
                         'viewer_min': 0.92,
                         'viewer_steps': [0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98]}},
 'topics': {'hdbscan_min_cluster_size': 15,
            'hdbscan_min_samples': 2,
            'min_df': 2,
            'ngram_max': 2,
            'nr_topics': 'auto',
            'random_state': 42,
            'umap_min_dist': 0.0,
            'umap_n_components': 15,
            'umap_n_neighbors': 8},
 'viewer': {'coupling_steps': [2, 3, 5, 10],
            'keyword_graph_min_cooccurrence': 2,
            'keyword_graph_min_docs': 3,
            'keyword_steps': [1, 2, 3],
            'layout_min_dist': 0.1,
            'layout_min_nodes': 2000,
            'layout_n_neighbors': 15,
            'layout_random_state': 42,
            'layout_scale': 2000.0,
            'max_display_edges': 100000,
            'max_embedded_edges': 1000000,
            'min_shared_keywords': 2,
            'min_shared_refs': 3,
            'quadratic_max_nodes': 2000,
            'year_max': 2025,
            'year_min': 1987}}

PRE_9B_ARTCON_IDENTITY = {"name": "ArtCon", "slug": "artcon", "prefix": "ArtCon"}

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

def test_no_config_is_refused_naming_every_way_to_give_one(workdir):
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    message = str(exc.value)
    assert "corpus.toml" in message
    assert "--config" in message
    assert "CORPUS_CONFIG" in message


def test_load_or_exit_refuses_non_zero_when_there_is_no_config(workdir, capsys):
    with pytest.raises(SystemExit) as exc:
        corpus_config.load_or_exit()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "configuration error" in err
    assert "CORPUS_CONFIG" in err


def test_no_config_writes_nothing(workdir):
    with pytest.raises(ConfigError):
        load_config(argv=[])
    assert list(workdir.iterdir()) == []


# ── ARTCON reproduces itself from artcon.toml ────────────────────────────────

@pytest.fixture
def artcon(monkeypatch):
    """artcon.toml, resolved from its own corpus directory, where the pinned
    artifact names are relative to both the file and the working directory."""
    monkeypatch.chdir(ARTCON_DIR)
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    return load_config(ARTCON_TOML, argv=[])


def test_artcon_toml_resolves_every_pre_9b_artifact_path(artcon):
    for key, pinned in PRE_9B_ARTCON_ARTIFACTS.items():
        assert artcon.artifact(key) == pinned, key


def test_artcon_toml_resolves_every_pre_9b_setting(artcon):
    settings = artcon.as_dict()
    settings.pop("artifacts")
    assert settings == PRE_9B_ARTCON_SETTINGS
    assert {"name": artcon.name, "slug": artcon.slug,
            "prefix": artcon.prefix} == PRE_9B_ARTCON_IDENTITY
    assert artcon.source_path == "ArtCon_from_zotero.csv"


def test_artcon_toml_resolves_under_its_directory_from_the_root(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    cfg = load_config(ARTCON_TOML, argv=[])
    for key, pinned in PRE_9B_ARTCON_ARTIFACTS.items():
        assert cfg.artifact(key) == f"data/artcon/{pinned}", key
    assert cfg.source_path == "data/artcon/ArtCon_from_zotero.csv"


def test_artcon_training_never_writes_over_the_adapter_being_read(artcon):
    assert artcon.artifact("adapter_dir") != artcon.artifact("adapter_out_dir")


# ── Neutral defaults ─────────────────────────────────────────────────────────

NEUTRAL_ARTIFACTS = {
    "canonical": "Cognition.csv",
    "semantic_embeddings": "Cognition_semantic_embeddings.npy",
    "finetuned_embeddings": "Cognition_finetuned_embeddings.npy",
    "lexical_embeddings": "Cognition_lexical_embeddings.npy",
    "index": "Cognition_semantic_index.csv",
    "lexical_index": "Cognition_lexical_index.csv",
    "semantic_record": "Cognition_semantic_embeddings.record.json",
    "finetuned_record": "Cognition_finetuned_embeddings.record.json",
    "lexical_record": "Cognition_lexical_embeddings.record.json",
    "topic_labels": "Cognition_topic_labels_semantic.json",
    "topic_labels_ft": "Cognition_topic_labels_finetuned.json",
    "topic_labels_lexical": "Cognition_topic_labels_lexical.json",
    "adapter_dir": "Cognition_adapter",
    "adapter_out_dir": "Cognition_adapter_new",
    # Unchanged by 9b: the viewer's own names.
    "graph_html": "graph.html",
    "paper_pages_dir": "papers",
    "viewer_entry": "index.html",
    "timeline_html": "timeline.html",
    "keyword_graph_html": "keyword_graph.html",
    "resolved_config": "corpus.resolved.json",
}


def test_configured_corpus_writes_under_its_own_output_dir(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])

    assert cfg.name == "Cognition"
    assert cfg.slug == "cognition"
    assert cfg.artifact("clusters") == os.path.join("out", "Cognition_clusters.csv")
    resolved = {key: cfg.artifact(key) for key in NEUTRAL_ARTIFACTS}
    assert resolved == {key: os.path.join("out", name)
                        for key, name in NEUTRAL_ARTIFACTS.items()}


def test_training_never_writes_over_the_adapter_being_read(workdir):
    """finetune_specter2.py writes adapter_out_dir; embed_specter2.py --finetuned
    reads adapter_dir. Collapsing them destroys a trained adapter on the next run."""
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.artifact("adapter_dir") != cfg.artifact("adapter_out_dir")


def test_configured_corpus_reads_no_artcon_artifact(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])

    paths = [cfg.source_path] + [cfg.artifact(k) for k in corpus_config.ARTIFACT_TEMPLATES]
    for needle in ("artcon", "specter2", "finnedtuned"):
        assert not [p for p in paths if needle in p.lower()], needle


def test_unnamed_corpus_gets_a_neutral_name(workdir):
    write_config(workdir, MINIMAL_CONFIG.replace('name = "Cognition"\n', ""))
    cfg = load_config(argv=[])
    assert cfg.name == corpus_config.DEFAULT_CORPUS_NAME
    assert cfg.artifact("index") == os.path.join(
        "out", f"{corpus_config.DEFAULT_CORPUS_NAME}_semantic_index.csv")


def test_defaults_carry_no_source_mapping_or_year_range():
    """What a corpus *is* comes from its file; the defaults describe none."""
    assert corpus_config.DEFAULTS["source"]["path"] is None
    assert corpus_config.DEFAULTS["source"]["fields"] == {}
    assert corpus_config.DEFAULTS["viewer"]["year_min"] is None
    assert corpus_config.DEFAULTS["viewer"]["year_max"] is None
    flat = repr(corpus_config.DEFAULTS) + repr(corpus_config.ARTIFACT_TEMPLATES)
    for needle in ("artcon", "specter2_emb", "specter2_index", "specter2finetuned",
                   "tfidf_", "finnedtuned", "1987", "2025", "abstract note",
                   "publication year"):
        assert needle not in flat.lower(), needle


def test_a_config_without_a_field_mapping_is_refused(workdir):
    write_config(workdir, """
        [source]
        path = "export.csv"
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    for field in ("key", "title", "abstract", "year"):
        assert f"[source.fields].{field}" in str(exc.value)


# ── Year range: configured, or the corpus's own ──────────────────────────────

def test_unset_years_are_derived_from_the_corpus(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.get("viewer.year_min") is None
    assert corpus_config.year_range(cfg, ["2003", "", "1998", None, "2011.0",
                                          "n.d."]) == (1998, 2011)


def test_configured_years_win_bound_by_bound(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [viewer]
        year_min = 1990
        """)
    cfg = load_config(argv=[])
    assert corpus_config.year_range(cfg, ["2003", "1998", "2011"]) == (1990, 2011)


def test_a_corpus_with_no_years_gets_a_one_year_span(workdir):
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    low, high = corpus_config.year_range(cfg, ["", None, "undated"])
    assert low == high
    assert corpus_config.year_range(cfg, []) == (low, high)


def test_a_non_integer_year_bound_is_refused(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [viewer]
        year_max = "2025"
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    assert "[viewer].year_max" in str(exc.value)


def test_an_inverted_year_range_is_refused_naming_both_keys(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [viewer]
        year_min = 2020
        year_max = 2010
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    assert "[viewer].year_min" in str(exc.value)
    assert "[viewer].year_max" in str(exc.value)


def test_equal_year_bounds_pin_a_single_year_corpus(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [viewer]
        year_min = 2015
        year_max = 2015
        """)
    cfg = load_config(argv=[])
    assert corpus_config.year_range(cfg, ["2015"]) == (2015, 2015)


# ── Space knobs: refused at load, not mid-run ────────────────────────────────

@pytest.mark.parametrize("space,body,key", [
    ("semantic", 'threshold = "high"', "threshold"),
    ("lexical", "threshold = true", "threshold"),
    ("lexical", "viewer_min = nan", "viewer_min"),
    ("finetuned", "viewer_min = inf", "viewer_min"),
    ("semantic", "viewer_default = -inf", "viewer_default"),
    ("semantic", 'viewer_default = "0.93"', "viewer_default"),
    ("lexical", 'viewer_steps = "0.1, 0.2"', "viewer_steps"),
    ("semantic", "viewer_steps = 0.93", "viewer_steps"),
    ("finetuned", 'viewer_steps = [0.92, "0.95"]', "viewer_steps"),
    ("semantic", "viewer_steps = [0.92, inf]", "viewer_steps"),
])
def test_a_bad_space_knob_is_refused_naming_the_key(workdir, space, body, key):
    write_config(workdir, MINIMAL_CONFIG + f"""
        [spaces.{space}]
        {body}
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(argv=[])
    assert f"[spaces.{space}].{key}" in str(exc.value)


def test_integer_space_knobs_are_numbers_too(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [spaces.lexical]
        threshold = 0
        viewer_steps = [0, 0.1, 1]
        """)
    cfg = load_config(argv=[])
    assert cfg.get("spaces.lexical.viewer_steps") == [0, 0.1, 1]


# ── regenerate_artcon.sh stops at the first failing stage ────────────────────

def test_regenerate_artcon_sh_stops_on_the_first_failure():
    lines = (ARTCON_DIR / "regenerate_artcon.sh").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#!/usr/bin/env bash"
    code = [line.strip() for line in lines[1:]
            if line.strip() and not line.strip().startswith("#")]
    assert code[0] == "set -euo pipefail", "set -e must precede every stage"


def test_regenerate_artcon_sh_runs_from_the_root_against_its_own_config():
    script = ARTCON_DIR / "regenerate_artcon.sh"
    code = [line.strip() for line in script.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]
    assert code[1] == 'cd "$(dirname "$0")/../.."', "stages must run from the root"
    assert (script.parent / "../..").resolve() == REPO_ROOT
    stages = [line for line in code if line.startswith("uv run")]
    assert stages
    for line in stages:
        args = line.split()
        if args[3] == "-m":           # a stage: python3 -m corpus_network.<stage>
            package, _, stage = args[4].partition(".")
            assert package == "corpus_network", line
            assert (REPO_ROOT / "src" / package / f"{stage}.py").is_file(), line
        else:                         # a comparison script: python3 scripts/<name>.py
            assert (REPO_ROOT / args[3]).is_file(), line
        config = args[args.index("--config") + 1]
        assert (REPO_ROOT / config).resolve() == ARTCON_TOML.resolve(), line


def test_annotation_adapter_defaults_to_the_corpus_directory_config():
    artcon_annotations = load_module(ARTCON_DIR / "artcon_annotations.py")
    assert Path(artcon_annotations.DEFAULT_CONFIG).resolve() == ARTCON_TOML.resolve()


def test_regenerate_artcon_sh_runs_every_stage_from_the_root(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "uv.log"
    stub = bin_dir / "uv"
    stub.write_text(f'#!/usr/bin/env bash\necho "$PWD|$*" >> {str(log)!r}\n',
                    encoding="utf-8")
    stub.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"}
    result = subprocess.run(["bash", str(ARTCON_DIR / "regenerate_artcon.sh")],
                            cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = log.read_text(encoding="utf-8").splitlines()
    assert calls
    for call in calls:
        cwd, _, args = call.partition("|")
        assert Path(cwd).resolve() == REPO_ROOT, call
        assert "--config data/artcon/artcon.toml" in args, call


# ── Config names a corpus ────────────────────────────────────────────────────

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
    write_config(workdir, MINIMAL_CONFIG)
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
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    with pytest.raises(ConfigError) as exc:
        cfg.require("openalex.contact")
    assert "openalex.contact" in str(exc.value)


# ── Optional input absent ────────────────────────────────────────────────────

def test_absent_optional_input_resolves_but_does_not_exist(workdir):
    """The theses/annotation CSV is optional; a consumer's os.path.exists gate
    must see a resolvable path that simply is not there."""
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    theses = cfg.artifact("annotations")
    assert theses == os.path.join("out", "Cognition_theses.csv")
    assert not os.path.exists(theses)


def test_annotation_is_off_by_default_even_with_legacy_files_present(workdir):
    """ARTCON's LLM files lying in the working directory do not switch the
    plugin on: annotation is opt-in, and a bare run names no source at all."""
    for name in ("claude_classifications.json", "gemini_classifications.json",
                 "claude_results.jsonl"):
        (workdir / name).write_text("[]", encoding="utf-8")
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.get("annotation.enabled") is False
    assert cfg.get("annotation.sources") == []
    assert cfg.get("annotation.claims") == []


def test_annotation_can_be_disabled_entirely(workdir):
    write_config(workdir, MINIMAL_CONFIG + """
        [annotation]
        enabled = false
        sources = []
        """)
    cfg = load_config(argv=[])
    assert cfg.get("annotation.enabled") is False


# ── Contact not configured ───────────────────────────────────────────────────

def test_contact_has_no_baked_in_default(workdir):
    write_config(workdir, MINIMAL_CONFIG)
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
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key is None


def test_api_key_read_from_the_configured_file(workdir):
    (workdir / "openalex_api_key.txt").write_text("  secret-key \n", encoding="utf-8")
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key == "secret-key"


def test_api_key_env_var_takes_precedence(workdir, monkeypatch):
    (workdir / "openalex_api_key.txt").write_text("from-file", encoding="utf-8")
    monkeypatch.setenv("OPENALEX_API_KEY", "from-env")
    write_config(workdir, MINIMAL_CONFIG)
    cfg = load_config(argv=[])
    assert cfg.openalex_api_key == "from-env"


def test_no_credential_value_is_stored_in_the_config_defaults():
    openalex = corpus_config.DEFAULTS["openalex"]
    assert set(openalex) >= {"api_key_file", "api_key_env"}
    assert "api_key" not in openalex


# ── Per-space thresholds ─────────────────────────────────────────────────────

def test_lexical_and_semantic_thresholds_are_separate(workdir):
    write_config(workdir, MINIMAL_CONFIG)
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
    """A configuration error must stop the run, not degrade to any defaults."""
    write_config(workdir, "[corpus\nname = \"broken\"\n")
    with pytest.raises(SystemExit) as exc:
        corpus_config.load_or_exit()
    assert exc.value.code == 2
    assert "configuration error" in capsys.readouterr().err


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

