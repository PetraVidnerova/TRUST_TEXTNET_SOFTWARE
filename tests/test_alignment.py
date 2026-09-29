"""
Tests for aligned representation spaces and the alignment guard.

Covers the I/O and edge-case matrix of story 3 on a small synthetic corpus.  No
test loads a model or touches the network: the lexical space and the coupling
matrix are built by the real scripts, and the semantic writer runs in-process
with its model loading and encoding stubbed out.

Run with:
    uv run python3 -m pytest test_alignment.py
"""
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import textwrap
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from launch import script_path
from corpus_network import alignment
from corpus_network import corpus_config
from corpus_network.corpus_config import ConfigError, load_config
from test_identity import (CONFIG, REPO_ROOT, SOURCE_ROWS, derived, make_corpus,
                           read_csv, run, write_csv)


def _import_under_artcon(name: str):
    """Import a pipeline script whose module level resolves a configuration.

    With no configuration a script now refuses at import, so the tests that
    only call its functions (with a cfg of their own) import it under
    ARTCON's file — what a bare run in the repository root resolved to
    before there was no fallback corpus.
    """
    previous = os.environ.get(corpus_config.CONFIG_ENV_VAR)
    os.environ[corpus_config.CONFIG_ENV_VAR] = str(REPO_ROOT / "data" / "artcon" / "artcon.toml")
    try:
        return importlib.import_module(f"corpus_network.{name}")
    finally:
        if previous is None:
            os.environ.pop(corpus_config.CONFIG_ENV_VAR, None)
        else:
            os.environ[corpus_config.CONFIG_ENV_VAR] = previous


ARTCON_DIR = REPO_ROOT / "data" / "artcon"

rebuild_spaces = _import_under_artcon("rebuild_spaces")

ID = "paper_id"
N = len(SOURCE_ROWS)

SEMANTIC_OFF = """
    [spaces.semantic]
    enabled = false
    """
FINETUNED_OFF = """
    [spaces.finetuned]
    enabled = false
    """
FINETUNED_ON = """
    [spaces.finetuned]
    enabled = true
    """
# Lexical and coupling only: everything a CPU with no model can build.
LEXICAL_ONLY = CONFIG + SEMANTIC_OFF + FINETUNED_OFF


def set_config(root: Path, body: str) -> None:
    (root / "corpus.toml").write_text(textwrap.dedent(body), encoding="utf-8")


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_enrichment(root: Path) -> None:
    """What find_openalex_ids.py and fetch_references.py would leave behind.

    The enriched corpus table is the canonical one plus an ``openalex_id`` per
    paper (derived from its identifier, so it survives a corpus change), and
    the references give the first three papers one shared citation.
    """
    corpus = read_csv(derived(root, "Mini.csv"))
    references = []
    for i, row in enumerate(corpus):
        row["openalex_id"] = f"https://openalex.org/W-{row[ID]}"
        cited = ("https://openalex.org/Wshared" if i < 3
                 else f"https://openalex.org/W-cited-{row[ID]}")
        references.append({"openalex_id": row["openalex_id"], "references": cited})
    write_csv(derived(root, "Mini_openalex.csv"), corpus)
    write_csv(derived(root, "Mini_references.csv"), references)


@pytest.fixture(scope="session")
def _rebuilt(tmp_path_factory):
    """A lexical-only corpus rebuilt from scratch: ingest, enrichment, rebuild.

    Nothing is prepared by hand — no semantic index, no cluster table.
    """
    root = make_corpus(tmp_path_factory.mktemp("aligned") / "corpus",
                       config=LEXICAL_ONLY, annotations=False)
    run("csv2csv.py", cwd=root)
    write_enrichment(root)
    result = run("rebuild_spaces.py", cwd=root)
    (root / "rebuild.out").write_text(result.stdout, encoding="utf-8")
    return root


@pytest.fixture
def rebuilt(_rebuilt, tmp_path):
    return Path(shutil.copytree(_rebuilt, tmp_path / "corpus"))


@pytest.fixture
def workdir_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    return tmp_path


def guard(root: Path, expect: int = 0):
    return run("verify_alignment.py", cwd=root, expect=expect)


def record(root: Path, name: str) -> dict:
    return json.loads(derived(root, name).read_text(encoding="utf-8"))


def rewrite_record(root: Path, name: str, **changes) -> None:
    data = {**record(root, name), **changes}
    derived(root, name).write_text(json.dumps(data), encoding="utf-8")


def corpus_ids(root: Path) -> list[str]:
    return [row[ID] for row in read_csv(derived(root, "Mini_openalex.csv"))]


def snapshot(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes()
            for p in sorted(root.rglob("*")) if p.is_file()}


# ── Aligned ──────────────────────────────────────────────────────────────────

def test_lexical_only_rebuild_from_scratch_passes_the_guard(rebuilt):
    # nothing the semantic space or clustering would write was needed
    for absent in ("Mini_semantic_index.csv", "Mini_clusters.csv",
                   "Mini_semantic_embeddings.npy", "Mini_finetuned_embeddings.npy"):
        assert not derived(rebuilt, absent).exists(), absent

    result = guard(rebuilt)
    assert "Alignment guard passed: 2 artifact(s) aligned." in result.stdout
    for key in ("lexical_embeddings", "coupling_npz"):
        assert f"aligned  {key} (" in result.stdout


def test_guard_lists_each_artifact_checked(rebuilt):
    out = guard(rebuilt).stdout
    assert "[spaces.lexical]" in out
    assert "[artifacts].coupling_npz" in out
    assert f"{N} rows" in out
    assert "[spaces.semantic] — not checked" in out
    assert "[spaces.finetuned] — not checked" in out


def test_rebuild_ran_the_writers_then_the_guard(rebuilt):
    out = (rebuilt / "rebuild.out").read_text(encoding="utf-8")
    assert out.index("embed_tfidf.py") < out.index("compute_coupling.py") \
        < out.index("Alignment guard passed")
    assert "uv run python3 -m corpus_network.cluster_papers --method louvain_tfidf" in out
    assert "-m corpus_network.topic_model --tfidf" in out
    assert "embed_specter2.py" not in out


def test_writers_record_the_paper_id_sequence_they_built_from(rebuilt):
    for name, array, key in (
            ("Mini_lexical_embeddings.record.json", "Mini_lexical_embeddings.npy",
             "lexical_embeddings"),
            ("Mini_coupling.record.json", "Mini_coupling.npz", "coupling_npz")):
        data = record(rebuilt, name)
        assert data["format"] == alignment.RECORD_FORMAT
        assert data["artifact"] == key
        assert data["paper_ids"] == corpus_ids(rebuilt)
        assert data["rows"] == N
        assert data["sha256"] == sha256(derived(rebuilt, array))
        assert data["source_table"].endswith("Mini_openalex.csv")


def test_index_only_writes_no_build_record(rebuilt):
    derived(rebuilt, "Mini_lexical_embeddings.record.json").unlink()
    run("embed_tfidf.py", "--index-only", cwd=rebuilt)
    assert not derived(rebuilt, "Mini_lexical_embeddings.record.json").exists()


# ── The semantic writer, with its model stubbed ──────────────────────────────

def load_script(name: str, root: Path, monkeypatch, *argv):
    """A fresh copy of a pipeline script, configured from ``root``.

    Scripts resolve their configuration at import, so each run imports the
    module anew under the working directory and command line it should see.
    """
    monkeypatch.chdir(root)
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    monkeypatch.setattr(sys, "argv", [name, *argv])
    spec = importlib.util.spec_from_file_location(
        f"_under_test_{Path(name).stem}_{uuid.uuid4().hex}", script_path(name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stub_model(module, monkeypatch):
    def load_model(finetuned=False):
        return SimpleNamespace(sep_token=" [SEP] "), \
            ("fine-tuned" if finetuned else "proximity"), "cpu"

    def encode_batch(texts, tokenizer, model, device):
        offset = 1.0 if model == "fine-tuned" else 0.0
        return np.array([[len(t), offset, sum(map(ord, t)) % 97] for t in texts],
                        dtype=np.float32)

    monkeypatch.setattr(module, "load_model", load_model)
    monkeypatch.setattr(module, "encode_batch", encode_batch)


def embed_semantic(root: Path, monkeypatch, *argv):
    module = load_script("embed_specter2.py", root, monkeypatch, *argv)
    stub_model(module, monkeypatch)
    module.main()
    return module


def test_semantic_writers_record_the_array_each_one_saved(rebuilt, monkeypatch):
    set_config(rebuilt, CONFIG)                     # all three spaces enabled
    embed_semantic(rebuilt, monkeypatch)
    semantic_record = derived(rebuilt, "Mini_semantic_embeddings.record.json").read_bytes()

    embed_semantic(rebuilt, monkeypatch, "--finetuned")

    for array, name, key in (
            ("Mini_semantic_embeddings.npy", "Mini_semantic_embeddings.record.json",
             "semantic_embeddings"),
            ("Mini_finetuned_embeddings.npy",
             "Mini_finetuned_embeddings.record.json", "finetuned_embeddings")):
        data = record(rebuilt, name)
        assert data["artifact"] == key
        assert data["sha256"] == sha256(derived(rebuilt, array)), key
        assert data["paper_ids"] == corpus_ids(rebuilt)
        assert data["rows"] == N
    # the fine-tuned run neither rewrote nor removed the semantic record
    assert derived(rebuilt, "Mini_semantic_embeddings.record.json").read_bytes() \
        == semantic_record
    assert md5(derived(rebuilt, "Mini_semantic_embeddings.npy")) \
        != md5(derived(rebuilt, "Mini_finetuned_embeddings.npy"))

    result = guard(rebuilt)
    assert "Alignment guard passed: 4 artifact(s) aligned." in result.stdout


def test_old_record_is_discarded_before_the_array_is_saved(rebuilt, monkeypatch):
    set_config(rebuilt, CONFIG)
    embed_semantic(rebuilt, monkeypatch)
    array = derived(rebuilt, "Mini_semantic_embeddings.npy")
    before = md5(array)

    module = load_script("embed_specter2.py", rebuilt, monkeypatch)
    stub_model(module, monkeypatch)

    def save_fails(*args, **kwargs):
        # the record must already be gone by the time the array is written
        assert not derived(rebuilt, "Mini_semantic_embeddings.record.json").exists()
        raise OSError("disk full")

    monkeypatch.setattr(module.np, "save", save_fails)
    with pytest.raises(OSError, match="disk full"):
        module.main()

    assert md5(array) == before
    assert not derived(rebuilt, "Mini_semantic_embeddings.record.json").exists()
    err = guard(rebuilt, expect=2).stderr
    assert "no build record" in err and "semantic_embeddings" in err


# ── Row-count divergence ─────────────────────────────────────────────────────

def test_row_count_divergence_names_the_artifact_and_both_counts(
        rebuilt, monkeypatch):
    """The 696-beside-704 case: a coupling matrix one paper short."""
    import scipy.sparse as sp
    monkeypatch.chdir(rebuilt)
    cfg = load_config(argv=[])
    sp.save_npz(cfg.artifact("coupling_npz"), sp.csr_matrix((N - 1, N - 1)))
    alignment.write_build_record(cfg, "coupling_npz", corpus_ids(rebuilt)[:-1],
                                 source="test")

    err = guard(rebuilt, expect=2).stderr
    assert "coupling_npz" in err
    assert f"array has {N - 1}, corpus has {N}" in err
    assert f"build record has {N - 1}, corpus has {N}" in err


# ── Same count, wrong order ──────────────────────────────────────────────────

def test_wrong_order_names_the_first_differing_row_and_paper_id(rebuilt):
    ids = corpus_ids(rebuilt)
    swapped = [ids[3], *ids[1:3], ids[0], *ids[4:]]
    rewrite_record(rebuilt, "Mini_lexical_embeddings.record.json", paper_ids=swapped)

    err = guard(rebuilt, expect=2).stderr
    assert "lexical_embeddings" in err and "[spaces.lexical]" in err
    assert f"row 0: build record holds {ids[3]!r}, corpus holds {ids[0]!r}" in err
    assert "1 more row(s) differ" in err


# ── No build record ──────────────────────────────────────────────────────────

def test_unrecorded_array_is_refused_naming_it_and_the_rebuild(rebuilt):
    array = derived(rebuilt, "Mini_lexical_embeddings.npy")
    before = md5(array)
    derived(rebuilt, "Mini_lexical_embeddings.record.json").unlink()

    err = guard(rebuilt, expect=2).stderr
    assert "no build record" in err
    assert "lexical_embeddings" in err
    assert "rebuild_spaces.py" in err
    assert md5(array) == before


def test_array_replaced_after_its_record_is_refused(rebuilt):
    array = derived(rebuilt, "Mini_lexical_embeddings.npy")
    array.write_bytes(array.read_bytes()[:-4] + b"\0\0\0\1")
    err = guard(rebuilt, expect=2).stderr
    assert "lexical_embeddings" in err and "changed since its build record" in err


@pytest.mark.parametrize("key,message", [
    ("format", "no 'format'"),
    ("sha256", "no 'sha256' digest"),
    ("artifact", "no 'artifact'"),
])
def test_a_partial_record_vouches_for_nothing(rebuilt, key, message):
    data = record(rebuilt, "Mini_lexical_embeddings.record.json")
    del data[key]
    derived(rebuilt, "Mini_lexical_embeddings.record.json").write_text(
        json.dumps(data), encoding="utf-8")

    err = guard(rebuilt, expect=2).stderr
    assert "lexical_embeddings" in err
    assert "is unusable" in err and message in err


def test_a_record_for_another_artifact_is_refused(rebuilt):
    rewrite_record(rebuilt, "Mini_lexical_embeddings.record.json",
                   artifact="semantic_embeddings")
    err = guard(rebuilt, expect=2).stderr
    assert "describes 'semantic_embeddings', not 'lexical_embeddings'" in err


# ── Unreadable or malformed artifacts ────────────────────────────────────────

def test_non_square_coupling_matrix_is_refused(rebuilt, monkeypatch):
    import scipy.sparse as sp
    monkeypatch.chdir(rebuilt)
    cfg = load_config(argv=[])
    sp.save_npz(cfg.artifact("coupling_npz"), sp.csr_matrix((N, N + 1)))
    alignment.write_build_record(cfg, "coupling_npz", corpus_ids(rebuilt),
                                 source="test")
    err = guard(rebuilt, expect=2).stderr
    assert f"matrix is not square — {N} rows, {N + 1} columns" in err


def test_unreadable_array_is_refused(rebuilt):
    derived(rebuilt, "Mini_lexical_embeddings.npy").write_bytes(b"not an array")
    err = guard(rebuilt, expect=2).stderr
    assert "lexical_embeddings" in err and "array cannot be read" in err


def test_unreadable_record_is_refused(rebuilt):
    derived(rebuilt, "Mini_coupling.record.json").write_text("{not json",
                                                             encoding="utf-8")
    err = guard(rebuilt, expect=2).stderr
    assert "coupling_npz" in err and "is unusable" in err


def test_corpus_without_usable_identity_is_refused(rebuilt):
    rows = read_csv(derived(rebuilt, "Mini_openalex.csv"))
    rows[2][ID] = ""
    write_csv(derived(rebuilt, "Mini_openalex.csv"), rows)
    err = guard(rebuilt, expect=2).stderr
    assert "Cannot verify alignment" in err
    assert f"1 of {N} rows have a blank 'paper_id'" in err


def test_corpus_with_a_duplicated_identifier_is_refused(rebuilt):
    """Two rows sharing an identifier cannot both be row i of an array."""
    rows = read_csv(derived(rebuilt, "Mini_openalex.csv"))
    rows[2][ID] = rows[5][ID]
    write_csv(derived(rebuilt, "Mini_openalex.csv"), rows)

    err = guard(rebuilt, expect=2).stderr
    assert "Cannot verify alignment" in err
    assert f"identifier(s) shared by more than one row: {rows[5][ID]}" in err
    # nothing was checked against a corpus that cannot address its own rows
    assert "lexical_embeddings" not in err


# ── The corpus tables themselves ─────────────────────────────────────────────

def test_stale_enriched_table_is_a_divergence(rebuilt):
    """The canonical corpus moved on; the enriched table, which the writers and
    the guard both read, did not."""
    rows = read_csv(derived(rebuilt, "Mini.csv"))
    rows[0], rows[1] = rows[1], rows[0]
    write_csv(derived(rebuilt, "Mini.csv"), rows)

    err = guard(rebuilt, expect=2).stderr
    assert "[artifacts].openalex" in err and "[artifacts].canonical" in err
    assert (f"row 0: enriched table holds {rows[1][ID]!r}, "
            f"canonical table holds {rows[0][ID]!r}") in err
    assert "find_openalex_ids.py" in err
    # the arrays were still checked
    assert "aligned  lexical_embeddings" in err


# ── Every divergence, not just the first ─────────────────────────────────────

def test_every_divergence_is_listed(rebuilt):
    rows = read_csv(derived(rebuilt, "Mini_openalex.csv"))
    rows[0], rows[1] = rows[1], rows[0]
    write_csv(derived(rebuilt, "Mini_openalex.csv"), rows)       # lexical + tables
    derived(rebuilt, "Mini_coupling.record.json").unlink()        # coupling
    shutil.copy(derived(rebuilt, "Mini_lexical_embeddings.npy"),         # fine-tuned
                derived(rebuilt, "Mini_finetuned_embeddings.npy"))
    set_config(rebuilt, LEXICAL_ONLY.replace(FINETUNED_OFF, FINETUNED_ON))

    err = guard(rebuilt, expect=2).stderr
    assert "lexical_embeddings" in err and "row 0: build record holds" in err
    assert "coupling_npz" in err and "no build record at" in err
    assert "finetuned_embeddings" in err and "[spaces.finetuned]" in err
    assert "enriched table holds" in err
    assert "across 3 of 3 built artifact(s) and the corpus tables" in err


# ── Space disabled ───────────────────────────────────────────────────────────

LEXICAL_OFF = CONFIG.replace("[spaces.lexical]", "[spaces.lexical]\n    enabled = false") \
    + FINETUNED_OFF


def test_disabled_space_is_not_checked(rebuilt):
    # the lexical array is now unrecorded — which would fail were it checked
    derived(rebuilt, "Mini_lexical_embeddings.record.json").unlink()
    set_config(rebuilt, LEXICAL_OFF)

    result = guard(rebuilt)
    assert "lexical_embeddings" not in result.stdout
    assert "[spaces.lexical] — not checked" in result.stdout


def test_disabled_space_is_not_rebuilt(workdir_defaults):
    set_config(workdir_defaults, LEXICAL_OFF)
    cfg = load_config(argv=[])
    scripts = [stage.command for stage in rebuild_spaces.plan(cfg)]
    assert scripts == ["embed_specter2.py", "compute_coupling.py",
                       "verify_alignment.py"]
    assert not any("tfidf" in cmd for cmd in rebuild_spaces.downstream(cfg))


def test_rebuild_plan_orders_semantic_finetuned_lexical(workdir_defaults):
    set_config(workdir_defaults, CONFIG)
    cfg = load_config(argv=[])
    assert [s.command for s in rebuild_spaces.plan(cfg)] == [
        "embed_specter2.py", "embed_specter2.py --finetuned", "embed_tfidf.py",
        "compute_coupling.py", "verify_alignment.py"]


# ── Enabled, not built ───────────────────────────────────────────────────────

def test_enabled_but_unbuilt_space_is_reported_not_built(rebuilt):
    set_config(rebuilt, LEXICAL_ONLY.replace(FINETUNED_OFF, FINETUNED_ON))
    result = guard(rebuilt)
    assert "not built  finetuned_embeddings" in result.stdout
    assert "Alignment guard passed: 2 artifact(s) aligned, 1 not built" in result.stdout


# ── The [spaces] configuration ───────────────────────────────────────────────

ALL_OFF = CONFIG.replace("[spaces.lexical]", "[spaces.lexical]\n    enabled = false") \
    + SEMANTIC_OFF + FINETUNED_OFF


def test_config_enabling_no_space_is_refused_at_load(rebuilt):
    set_config(rebuilt, ALL_OFF)
    err = guard(rebuilt, expect=2).stderr
    assert "configuration error" in err and "[spaces]" in err
    assert "Canonical corpus" not in err


def test_resolver_refuses_no_enabled_space(workdir_defaults):
    set_config(workdir_defaults, ALL_OFF)
    with pytest.raises(ConfigError, match=r"\[spaces\] enables no representation space"):
        load_config(argv=[])


def test_resolver_refuses_a_non_boolean_switch(workdir_defaults):
    set_config(workdir_defaults, CONFIG.replace(
        "[spaces.lexical]", '[spaces.lexical]\n    enabled = "false"'))
    with pytest.raises(ConfigError, match=r"\[spaces.lexical\].enabled must be true or false"):
        load_config(argv=[])


def test_resolver_refuses_a_space_entry_that_is_not_a_table(workdir_defaults):
    set_config(workdir_defaults, CONFIG + """
    [spaces]
    semantic = false
    """)
    with pytest.raises(ConfigError, match=r"\[spaces\]\.semantic must be a table"):
        load_config(argv=[])


def test_resolver_refuses_an_unknown_space(workdir_defaults):
    set_config(workdir_defaults, CONFIG + """
    [spaces.lexcial]
    enabled = false
    """)
    with pytest.raises(ConfigError, match=r"\[spaces\.lexcial\] is not a representation space"):
        load_config(argv=[])


def test_defaults_enable_all_three_spaces(workdir_defaults):
    set_config(workdir_defaults, CONFIG)
    cfg = load_config(argv=[])
    assert cfg.enabled_spaces == ["semantic", "finetuned", "lexical"]
    assert cfg.artifact("coupling_record") == os.path.join(
        "derived", "Mini_coupling.record.json")
    assert cfg.artifact("lexical_record") == os.path.join(
        "derived", "Mini_lexical_embeddings.record.json")


# ── Corpus changed ───────────────────────────────────────────────────────────

def test_rebuild_follows_a_corpus_that_gained_a_paper(rebuilt):
    rows = read_csv(rebuilt / "export.csv")
    rows.append({**rows[0], "Key": "NEWPAPER", "Title": "a later addition",
                 "DOI": "10.1000/new.1"})
    write_csv(rebuilt / "export.csv", rows)
    run("csv2csv.py", cwd=rebuilt)
    write_enrichment(rebuilt)
    # the arrays on disk now describe the old corpus
    assert f"array has {N}, corpus has {N + 1}" in guard(rebuilt, expect=2).stderr

    result = run("rebuild_spaces.py", cwd=rebuilt)
    assert "Alignment guard passed: 2 artifact(s) aligned." in result.stdout
    for name in ("Mini_lexical_embeddings.record.json", "Mini_coupling.record.json"):
        data = record(rebuilt, name)
        assert data["rows"] == N + 1
        assert data["paper_ids"][-1] == "NEWPAPER"


# ── Rebuild stage fails ──────────────────────────────────────────────────────

def test_rebuild_stops_at_the_failing_stage(rebuilt):
    """Pre-flight passes — every file exists and the corpus is sound — and the
    coupling script then refuses a reference file with nothing in it."""
    derived(rebuilt, "Mini_references.csv").write_text("", encoding="utf-8")
    # the lexical stage must visibly run: take away what it writes
    derived(rebuilt, "Mini_lexical_embeddings.npy").unlink()
    derived(rebuilt, "Mini_lexical_embeddings.record.json").unlink()
    coupling_before = derived(rebuilt, "Mini_coupling.npz").read_bytes()
    coupling_record_before = derived(rebuilt, "Mini_coupling.record.json").read_bytes()

    result = run("rebuild_spaces.py", cwd=rebuilt, expect=2)
    assert "rebuild not started" not in result.stderr
    assert "holds no reference rows — either no paper has an OpenAlex id" in result.stderr
    assert "stopped at stage 'coupling matrix' (compute_coupling.py): " \
           "exited with status 2" in result.stderr
    assert "not run: 'alignment guard'" in result.stderr
    assert "stage 3/3" not in result.stdout
    assert "Alignment guard" not in result.stdout + result.stderr
    # the stage before it ran and recorded what it wrote…
    assert record(rebuilt, "Mini_lexical_embeddings.record.json")["sha256"] \
        == sha256(derived(rebuilt, "Mini_lexical_embeddings.npy"))
    # …and the failing stage wrote nothing
    assert derived(rebuilt, "Mini_coupling.npz").read_bytes() == coupling_before
    assert derived(rebuilt, "Mini_coupling.record.json").read_bytes() \
        == coupling_record_before


def test_rebuild_checks_every_prerequisite_before_the_first_stage(rebuilt):
    derived(rebuilt, "Mini_references.csv").unlink()
    set_config(rebuilt, LEXICAL_ONLY.replace(FINETUNED_OFF, FINETUNED_ON))
    derived(rebuilt, "Mini_lexical_embeddings.npy").unlink()

    result = run("rebuild_spaces.py", cwd=rebuilt, expect=2)
    assert "rebuild not started" in result.stderr
    assert "fine-tuned embeddings" in result.stderr and "adapter_dir" in result.stderr
    assert "Mini_references.csv" in result.stderr
    assert "── stage" not in result.stdout
    assert not derived(rebuilt, "Mini_lexical_embeddings.npy").exists()


def drop_openalex_ids(root: Path) -> None:
    rows = read_csv(derived(root, "Mini_openalex.csv"))
    fields = [f for f in rows[0] if f != "openalex_id"]
    write_csv(derived(root, "Mini_openalex.csv"),
              [{f: row[f] for f in fields} for row in rows], fields)


def blank_an_identifier(root: Path) -> None:
    rows = read_csv(derived(root, "Mini_openalex.csv"))
    rows[2][ID] = ""
    write_csv(derived(root, "Mini_openalex.csv"), rows)


def duplicate_an_identifier(root: Path) -> None:
    rows = read_csv(derived(root, "Mini_openalex.csv"))
    rows[2][ID] = rows[5][ID]
    write_csv(derived(root, "Mini_openalex.csv"), rows)


def move_the_canonical_table_on(root: Path) -> None:
    """The canonical corpus changes; the enriched table stays where it was."""
    rows = read_csv(derived(root, "Mini.csv"))
    rows[0], rows[1] = rows[1], rows[0]
    write_csv(derived(root, "Mini.csv"), rows)


@pytest.mark.parametrize("break_corpus, expected", [
    (drop_openalex_ids, "has no 'openalex_id' column"),
    (blank_an_identifier, f"1 of {N} rows have a blank 'paper_id'"),
    (duplicate_an_identifier, "identifier(s) shared by more than one row"),
    (move_the_canonical_table_on, "corpus tables"),
])
def test_rebuild_refuses_a_corpus_problem_before_the_first_stage(
        rebuilt, break_corpus, expected):
    """Every one of these would otherwise surface at the coupling stage, after
    every embedding has been computed."""
    break_corpus(rebuilt)
    derived(rebuilt, "Mini_lexical_embeddings.npy").unlink()

    result = run("rebuild_spaces.py", cwd=rebuilt, expect=2)
    assert "rebuild not started" in result.stderr
    assert expected in result.stderr
    assert "── stage" not in result.stdout
    assert not derived(rebuilt, "Mini_lexical_embeddings.npy").exists()


# ── No CUDA ──────────────────────────────────────────────────────────────────

def test_rebuild_without_cuda_warns_and_runs_the_semantic_stage(
        rebuilt, monkeypatch, capsys):
    """The embedders fall back to CPU, so a missing GPU is a warning, not a
    refusal — the one path that would otherwise strand a CPU-only rebuild."""
    set_config(rebuilt, LEXICAL_ONLY.replace(SEMANTIC_OFF, ""))   # semantic on
    module = load_script("rebuild_spaces.py", rebuilt, monkeypatch)
    assert "semantic" in module.CFG.enabled_spaces
    monkeypatch.setattr(module, "cuda_available", lambda: False)
    ran = []

    def fake_run(command, **kwargs):
        assert command[1] == "-m", command         # python3 -m corpus_network.<stage>
        stage = command[2].removeprefix("corpus_network.") + ".py"
        ran.append(stage + "".join(f" {a}" for a in command[3:]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    module.main()                                   # must not raise SystemExit

    captured = capsys.readouterr()
    assert "no CUDA device available" in captured.err
    assert ran == ["embed_specter2.py", "embed_tfidf.py", "compute_coupling.py",
                   "verify_alignment.py"]
    assert "Rebuild complete and aligned." in captured.out


# ── A corpus with nothing coupled ────────────────────────────────────────────

def test_coupling_with_no_shared_reference_is_an_empty_matrix(rebuilt):
    """No two papers cite the same work: zero pairs, and the guard still passes
    — an empty matrix is aligned, not broken."""
    import scipy.sparse as sp
    references = read_csv(derived(rebuilt, "Mini_references.csv"))
    for row in references:
        row["references"] = f"https://openalex.org/W-only-{row['openalex_id']}"
    write_csv(derived(rebuilt, "Mini_references.csv"), references)

    result = run("compute_coupling.py", cwd=rebuilt)
    assert "Non-zero pairs: 0" in result.stdout
    assert "Coupling scores" not in result.stdout

    matrix = sp.load_npz(derived(rebuilt, "Mini_coupling.npz"))
    assert matrix.shape == (N, N)
    assert matrix.nnz == 0
    assert read_csv(derived(rebuilt, "Mini_coupling.csv")) == []   # header only
    assert record(rebuilt, "Mini_coupling.record.json")["paper_ids"] \
        == corpus_ids(rebuilt)
    assert "Alignment guard passed: 2 artifact(s) aligned." in guard(rebuilt).stdout


# ── --config reaches every stage ─────────────────────────────────────────────

def test_config_rebuild_writes_only_under_that_configs_output_dir(_rebuilt, tmp_path):
    """Run from inside one corpus while naming another: a child stage that lost
    the --config would silently rebuild the corpus in the working directory."""
    here = Path(shutil.copytree(_rebuilt, tmp_path / "here"))
    there = Path(shutil.copytree(_rebuilt, tmp_path / "there"))
    for root in (here, there):
        for name in ("Mini_lexical_embeddings.npy", "Mini_lexical_embeddings.record.json",
                     "Mini_coupling.npz", "Mini_coupling.record.json"):
            derived(root, name).unlink()
    before = snapshot(here)
    config = there / "corpus.toml"

    result = run("rebuild_spaces.py", "--config", str(config), cwd=here)

    assert snapshot(here) == before
    for name in ("Mini_lexical_embeddings.npy", "Mini_lexical_embeddings.record.json",
                 "Mini_coupling.npz", "Mini_coupling.record.json"):
        assert derived(there, name).exists(), name
    assert "Alignment guard passed: 2 artifact(s) aligned." in result.stdout
    assert f"-m corpus_network.topic_model --tfidf --config {config}" in result.stdout


# ── ARTCON's own coupling matrix ─────────────────────────────────────────────

ARTCON_INPUTS = ("ArtCon_openalex.csv", "ArtCon_references.csv", "ArtCon_coupling.npz")


@pytest.mark.skipif(not all((ARTCON_DIR / name).exists() for name in ARTCON_INPUTS),
                    reason="ARTCON's untracked data artifacts are not present")
def test_artcon_coupling_from_the_corpus_table_matches_the_matrix_on_disk(
        monkeypatch):
    """Taking row order from the corpus table instead of the cluster table
    leaves ARTCON's matrix unchanged — except that papers sharing an OpenAlex
    id now all receive its references, where only the last of them used to.
    Computed in memory; nothing is written."""
    import scipy.sparse as sp
    compute_coupling = _import_under_artcon("compute_coupling")
    monkeypatch.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    cfg = load_config(ARTCON_DIR / "artcon.toml", cwd=REPO_ROOT, argv=[])
    rows, _ = compute_coupling.load_papers(cfg)
    matrix, _ = compute_coupling.coupling_matrix(
        rows, compute_coupling.load_references(cfg), printer=lambda *a: None)
    on_disk = sp.load_npz(cfg.artifact("coupling_npz"))
    assert matrix.shape == on_disk.shape

    # Rows the one-row-per-id mapping left out: every holder of a shared id
    # but the last.
    last = {}
    for i, row in enumerate(rows):
        oid = row.get("openalex_id") or ""
        if oid.startswith("https://openalex.org/"):
            last[oid] = i
    dropped = [i for i, row in enumerate(rows)
               if (row.get("openalex_id") or "").startswith("https://openalex.org/")
               and last[row["openalex_id"]] != i]
    keep = np.setdiff1d(np.arange(matrix.shape[0]), dropped)
    new, old = matrix.tocsr(), on_disk.tocsr()
    assert (new[keep][:, keep] != old[keep][:, keep]).nnz == 0
