"""
Tests for the annotation plugin (annotation.py) and its consumers.

Covers the I/O and edge-case matrix of story 6 on synthetic corpora only:

  * default corpus, no [annotation]  → core path runs; no stance column,
    control, page section or timeline; no annotation file is opened;
    classify_theses.py / export_timeline.py exit 0 saying annotation is off
  * a non-ARTCON claim set           → NLI writes <key>__stance/__score; the
    viewer offers the NLI source colouring by those claims
  * an external JSONL file           → a selectable source in viewer and pages,
    labelled from configuration
  * unknown paper ids / claim keys   → skipped, counted per source
  * malformed records                → skipped with their line number
  * --method stance, annotation off  → refused, naming [annotation]
  * ARTCON-shaped files              → the corpus-local adapter converts them
  * enabled-but-broken configuration → ConfigError at load

Run with:
    uv run python3 -m pytest test_annotation.py
"""
import csv
import importlib
import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from launch import command, load_module
from corpus_network import annotation
from corpus_network import corpus_config
from corpus_network.corpus_config import ConfigError, load_config
from test_identity import (CONFIG, REPO_ROOT, SOURCE_ROWS, build_pipeline, derived,
                           js_const, page_for, run)

ID = annotation.ID_COLUMN
KEYS = [row["Key"] for row in SOURCE_ROWS]

# Markers no page may carry when annotation is off.
OFF_MARKERS = ("clf-", "CLF_", "STANCE", "cluster_stance", "toggleReason",
               "Classifications", "stance-badge")

# A claim set with nothing to do with ARTCON's.
THREE_CLAIMS = """
    [annotation]
    enabled = true
    nli_label = "Zero-shot"

    [[annotation.claims]]
    key   = "replicates"
    topic = "whether the finding replicates"
    pro   = "The finding replicates."
    con   = "The finding does not replicate."
    label = "Replicates?"

    [[annotation.claims]]
    key   = "scales"
    topic = "whether the method scales"
    pro   = "The method scales."
    con   = "The method does not scale."

    [[annotation.claims]]
    key   = "open_data"
    topic = "whether the data are open"
    pro   = "The data are open."
    con   = "The data are closed."
    """

# Added to the classified fixture: its topic contains "supports", so only a
# classifier that reads the label it picked — not any label mentioning
# "supports" — gets neutral right.
EVIDENCE_CLAIM = """
    [[annotation.claims]]
    key   = "evidence"
    topic = "whether the evidence supports the model"
    pro   = "The evidence fits the model."
    con   = "The evidence contradicts the model."
    """
CLAIMED_KEYS = ["replicates", "scales", "open_data", "evidence"]

REVIEWER_SOURCE = """
    [[annotation.sources]]
    name  = "reviewer"
    label = "Second reader"
    path  = "reviewer.jsonl"
    """

# 12 papers: the stance clusterer's default minimum cluster size (15) would
# label them all noise.
SMALL_STANCE = CONFIG.replace(
    "    louvain_seed = 42",
    "    louvain_seed = 42\n    hdbscan_stance_min_cluster_size = 2")


def stance_for(key: str, claim: str) -> str:
    return annotation.STANCES[sum(map(ord, key + claim)) % 3]


def reviewer_lines(keys, claims=("replicates", "scales", "open_data")) -> str:
    return "".join(json.dumps({"paper_id": k, "claim": c, "stance": stance_for(k, c),
                               "reason": f"{k} on {c}"}) + "\n"
                   for k in keys for c in claims)


def graph_html(root: Path, *extra) -> str:
    run("export_html.py", *extra, cwd=root)
    return derived(root, "graph.html").read_text(encoding="utf-8")


# ── Configuration ────────────────────────────────────────────────────────────

MINIMAL = textwrap.dedent(CONFIG)


def cfg_from(tmp_path: Path, body: str):
    (tmp_path / "corpus.toml").write_text(MINIMAL + textwrap.dedent(body),
                                          encoding="utf-8")
    return load_config(cwd=tmp_path, argv=[])


def test_annotation_is_off_by_default(tmp_path):
    cfg = cfg_from(tmp_path, "")
    assert annotation.enabled(cfg) is False
    with pytest.raises(annotation.AnnotationOff):
        annotation.load_sources(cfg, KEYS)


def test_enabled_without_claims_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="declares no claims"):
        cfg_from(tmp_path, "[annotation]\nenabled = true\n")


def test_duplicate_claim_keys_are_refused(tmp_path):
    body = THREE_CLAIMS.replace('key   = "scales"', 'key   = "replicates"')
    with pytest.raises(ConfigError, match="'replicates' twice"):
        cfg_from(tmp_path, body)


@pytest.mark.parametrize("path", ["legacy.json", "table.csv", "no_extension"])
def test_unknown_source_format_is_refused(tmp_path, path):
    body = THREE_CLAIMS + REVIEWER_SOURCE.replace("reviewer.jsonl", path)
    with pytest.raises(ConfigError, match="unknown source format"):
        cfg_from(tmp_path, body)


def test_declared_format_other_than_jsonl_is_refused(tmp_path):
    body = THREE_CLAIMS + REVIEWER_SOURCE + '    format = "json"\n'
    with pytest.raises(ConfigError, match="unknown source format 'json'"):
        cfg_from(tmp_path, body)


def test_source_may_not_take_the_nli_name(tmp_path):
    body = THREE_CLAIMS + REVIEWER_SOURCE.replace('"reviewer"', '"nli"')
    with pytest.raises(ConfigError, match="reserved for the NLI table"):
        cfg_from(tmp_path, body)


def test_duplicate_source_names_are_refused(tmp_path):
    with pytest.raises(ConfigError, match="source 'reviewer' twice"):
        cfg_from(tmp_path, THREE_CLAIMS + REVIEWER_SOURCE + REVIEWER_SOURCE)


def test_enabled_must_be_a_boolean(tmp_path):
    with pytest.raises(ConfigError, match="enabled must be true or false"):
        cfg_from(tmp_path, '[annotation]\nenabled = "false"\n')


def test_claim_needs_every_statement(tmp_path):
    body = THREE_CLAIMS.replace('    con   = "The data are closed."\n', "")
    with pytest.raises(ConfigError, match="non-empty string 'con'"):
        cfg_from(tmp_path, body)


def test_claims_keep_declaration_order_and_default_their_label(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS)
    claims = annotation.claims(cfg)
    assert [c["key"] for c in claims] == ["replicates", "scales", "open_data"]
    assert claims[0]["label"] == "Replicates?"
    assert claims[1]["label"] == "scales"


# ── Loading sources ──────────────────────────────────────────────────────────

def test_jsonl_source_joins_on_paper_id(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS + REVIEWER_SOURCE)
    (tmp_path / "reviewer.jsonl").write_text(reviewer_lines(KEYS), encoding="utf-8")
    [src] = annotation.load_sources(cfg, KEYS, printer=lambda *_: None)
    assert (src.name, src.label) == ("reviewer", "Second reader")
    assert src.data[KEYS[0]]["scales"] == (stance_for(KEYS[0], "scales"),
                                           f"{KEYS[0]} on scales")
    assert src.n_stances == 3 * len(KEYS)


def test_unknown_ids_and_claims_are_counted_per_source(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS + REVIEWER_SOURCE)
    text = (reviewer_lines(KEYS[:2])
            + reviewer_lines(["GHOST1", "GHOST2"], claims=("scales",))
            + reviewer_lines(KEYS[:1], claims=("unknown_claim",)))
    (tmp_path / "reviewer.jsonl").write_text(text, encoding="utf-8")
    lines = []
    [src] = annotation.load_sources(cfg, KEYS, printer=lines.append)
    out = "\n".join(lines)
    assert set(src.data) == set(KEYS[:2])
    assert "3 annotation record(s) name a paper or claim absent" in out
    assert "reviewer: 2 record(s) skipped — 2 identifier(s) not in this corpus" in out
    assert "GHOST1, GHOST2" in out
    assert ("reviewer: 1 record(s) skipped — 1 claim key(s) not in the configured "
            "claim set (unknown_claim)") in out


def test_malformed_records_are_skipped_with_their_line_number(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS + REVIEWER_SOURCE)
    good = reviewer_lines(KEYS[:1], claims=("scales",))
    text = (good                                                     # line 1
            + "{not json\n"                                          # line 2
            + json.dumps({"paper_id": KEYS[1], "claim": "scales",
                          "stance": "positive"}) + "\n"              # line 3
            + "\n"                                                   # blank
            + json.dumps({"paper_id": KEYS[2], "claim": "scales"}) + "\n"   # 5
            + reviewer_lines(KEYS[3:4], claims=("scales",)))         # line 6
    (tmp_path / "reviewer.jsonl").write_text(text, encoding="utf-8")
    lines = []
    [src] = annotation.load_sources(cfg, KEYS, printer=lines.append)
    out = "\n".join(lines)
    assert set(src.data) == {KEYS[0], KEYS[3]}
    assert "3 malformed record(s) skipped" in out
    assert "line 2: not valid JSON" in out
    assert "line 3: stance 'positive' is not one of supports, opposes, neutral" in out
    assert "line 5: missing or non-string 'stance'" in out


def test_absent_source_file_is_reported_not_fatal(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS + REVIEWER_SOURCE)
    lines = []
    assert annotation.load_sources(cfg, KEYS, printer=lines.append) == []
    assert any("reviewer.jsonl not found" in line for line in lines)


def test_nli_table_is_a_source(tmp_path):
    cfg = cfg_from(tmp_path, THREE_CLAIMS)
    table = tmp_path / "derived" / "Mini_theses.csv"
    assert Path(annotation.nli_table_path(cfg)).resolve() == table.resolve()
    table.parent.mkdir(parents=True, exist_ok=True)
    with open(table, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ID, "title", "replicates__stance", "replicates__score",
                         "retired__stance", "retired__score"])
        writer.writerow([KEYS[0], "t", "supports", "0.91", "opposes", "0.5"])
        writer.writerow([KEYS[1], "t", "maybe", "0.4", "", ""])
        writer.writerow(["GHOST", "t", "opposes", "0.7", "", ""])
    lines = []
    [src] = annotation.load_sources(cfg, KEYS, printer=lines.append)
    out = "\n".join(lines)
    assert (src.name, src.label, src.kind) == ("nli", "Zero-shot", "nli")
    assert src.data == {KEYS[0]: {"replicates": ("supports", "confidence 0.91")}}
    assert "line 3: replicates__stance 'maybe'" in out
    assert "nli: 1 record(s) skipped — 1 identifier(s) not in this corpus (GHOST)" in out
    assert "claim key(s) not in the configured claim set (retired)" in out


# ── The core path with annotation off ────────────────────────────────────────

@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    """A corpus with no [annotation], with annotation files lying around that
    would crash anything that tried to open them: each is a directory."""
    root = build_pipeline(tmp_path_factory.mktemp("plain") / "corpus",
                          annotations=False)
    for trap in (derived(root, "Mini_theses.csv"), root / "stances.jsonl",
                 root / "claude_classifications.json"):
        trap.mkdir()
    # A stale stance column from some earlier annotated run.
    clusters = derived(root, "Mini_clusters.csv")
    with open(clusters, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(clusters, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "cluster_stance"])
        writer.writeheader()
        writer.writerows({**row, "cluster_stance": "0"} for row in rows)
    return root


def test_off_graph_carries_no_annotation(plain):
    html = graph_html(plain)
    for marker in OFF_MARKERS:
        assert marker not in html, marker


def test_off_pages_carry_no_annotation(plain):
    run("export_paper_pages.py", cwd=plain)
    for key in KEYS:
        page = page_for(plain, key)
        for marker in OFF_MARKERS + ("<script", "Stance (HDBSCAN)"):
            assert marker not in page, (key, marker)


def test_off_classify_exits_zero_saying_why(plain):
    result = run("classify_theses.py", cwd=plain)
    assert "annotation is off" in result.stdout


def test_off_timeline_exits_zero_saying_why(plain):
    result = run("export_timeline.py", cwd=plain)
    assert "annotation is off" in result.stdout
    assert not derived(plain, "timeline.html").exists()


def test_off_stance_clustering_is_refused_naming_annotation(plain):
    result = run("cluster_papers.py", "--method", "stance", cwd=plain, expect=2)
    assert "[annotation]" in result.stderr


def test_off_clustering_all_skips_stance_saying_why(plain):
    # The fixture builds no keywords table, and `all` needs one (a pre-existing
    # limit of `all`, not the plugin's), so the run stops later; what matters
    # here is that stance clustering was skipped up front, and said so.
    result = subprocess.run(command("cluster_papers.py"),
                            cwd=plain, capture_output=True, text=True)
    assert "stance clustering skipped: annotation is off" in result.stdout
    assert "Building stance matrix" not in result.stdout


def test_off_clustering_drops_a_stale_stance_column(tmp_path, plain):
    import shutil
    root = Path(shutil.copytree(plain, tmp_path / "copy"))
    result = run("cluster_papers.py", "--method", "louvain_tfidf", cwd=root)
    assert "dropped the stale cluster_stance column" in result.stdout
    with open(derived(root, "Mini_clusters.csv"), newline="", encoding="utf-8") as f:
        assert "cluster_stance" not in next(csv.reader(f))


# ── A non-ARTCON claim set, classified and shown ─────────────────────────────

class FakeNLI:
    """Stands in for the zero-shot pipeline: picks a label from the abstract."""

    def __call__(self, abstracts, candidate_labels, hypothesis_template, multi_label):
        out = []
        for text in abstracts:
            pick = sum(map(ord, text + candidate_labels[0])) % 3
            labels = [candidate_labels[pick]] + [
                l for i, l in enumerate(candidate_labels) if i != pick]
            out.append({"labels": labels, "scores": [0.8, 0.15, 0.05]})
        return out


@pytest.fixture(scope="module")
def claimed(tmp_path_factory):
    root = build_pipeline(tmp_path_factory.mktemp("claimed") / "corpus",
                          config=(SMALL_STANCE + THREE_CLAIMS + EVIDENCE_CLAIM
                                  + REVIEWER_SOURCE),
                          annotations=False)
    (root / "reviewer.jsonl").write_text(reviewer_lines(KEYS), encoding="utf-8")

    # classify_theses.py in-process, with the model replaced by FakeNLI.
    mp = pytest.MonkeyPatch()
    mp.chdir(root)
    mp.setattr(sys, "argv", ["classify_theses.py"])
    mp.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    sys.modules.pop("corpus_network.classify_theses", None)
    try:
        module = importlib.import_module("corpus_network.classify_theses")
        mp.setattr(module, "load_pipeline", lambda model: FakeNLI())
        module.main()
    finally:
        sys.modules.pop("corpus_network.classify_theses", None)
        mp.undo()
    return root


def test_nli_writes_stance_and_score_per_claim(claimed):
    with open(derived(claimed, "Mini_theses.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r[ID] for r in rows] == KEYS
    claims = {c["key"]: c for c in annotation.claims(
        load_config(cwd=claimed, argv=[]))}
    assert list(claims) == CLAIMED_KEYS
    # FakeNLI's pick, recomputed: label 0 supports, 1 opposes, 2 neutral.
    for row in rows:
        abstract = (row["abstract"] or "").strip() or "No abstract available."
        for key, claim in claims.items():
            pick = sum(map(ord, abstract + f"supports the view that {claim['pro']}")) % 3
            assert row[f"{key}__stance"] == annotation.STANCES[pick], (row[ID], key)
            assert float(row[f"{key}__score"]) == 0.8
    # The claim whose topic says "supports" really does come out neutral
    # somewhere, so the check above covers that case.
    assert "neutral" in {r["evidence__stance"] for r in rows}


def test_viewer_offers_nli_and_file_sources_by_claim(claimed):
    html = graph_html(claimed)
    assert js_const(html, "CLF_SOURCES") == ["nli", "reviewer"]
    assert js_const(html, "CLF_SOURCE_LABELS") == {"nli": "Zero-shot",
                                                  "reviewer": "Second reader"}
    assert [c["key"] for c in js_const(html, "CLF_CLAIMS")] == CLAIMED_KEYS
    nodes = js_const(html, "CLF_NODE_DATA")
    index = list(csv.DictReader(open(derived(claimed, "Mini_semantic_index.csv"),
                                     encoding="utf-8")))
    for node, row in enumerate(index):
        assert nodes[str(node)]["scales"]["reviewer"] == stance_for(row[ID], "scales")
    assert '<option value="reviewer">Second reader</option>' in html


def test_pages_show_every_source_labelled_from_config(claimed):
    run("export_paper_pages.py", cwd=claimed)
    page = page_for(claimed, KEYS[0])
    assert "<th>Zero-shot</th><th>Second reader</th>" in page
    assert "Replicates?" in page
    assert f"{KEYS[0]} on scales" in page


def test_timeline_charts_the_chosen_source(claimed):
    result = run("export_timeline.py", "--source", "reviewer", cwd=claimed)
    assert "source reviewer" in result.stdout
    html = derived(claimed, "timeline.html").read_text(encoding="utf-8")
    charts = json.loads(re.search(r"const CHARTS = (.*?);\n", html, re.S).group(1))
    assert [c["key"] for c in charts] == CLAIMED_KEYS
    total = sum(sum(c[s]) for s in annotation.STANCES for c in charts[:1])
    assert total == len(KEYS)


def test_timeline_defaults_to_the_nli_source(claimed):
    result = run("export_timeline.py", cwd=claimed)
    assert "source nli" in result.stdout


def test_timeline_refuses_an_unknown_source(claimed):
    result = run("export_timeline.py", "--source", "nobody", cwd=claimed, expect=2)
    assert "known: nli, reviewer" in result.stderr


def test_stance_vectors_follow_the_nli_table_by_paper_id(claimed):
    """load_stance's rows are the encoded <key>__stance values, joined by
    paper_id — asked for in an order that is not the table's."""
    with open(derived(claimed, "Mini_theses.csv"), newline="", encoding="utf-8") as f:
        table = {r[ID]: r for r in csv.DictReader(f)}
    ids = list(reversed(KEYS))
    mp = pytest.MonkeyPatch()
    mp.chdir(claimed)
    mp.setattr(sys, "argv", ["cluster_papers.py"])
    mp.delenv(corpus_config.CONFIG_ENV_VAR, raising=False)
    sys.modules.pop("corpus_network.cluster_papers", None)
    try:
        module = importlib.import_module("corpus_network.cluster_papers")
        mat = module.load_stance(ids)
    finally:
        sys.modules.pop("corpus_network.cluster_papers", None)
        mp.undo()
    enc = module.STANCE_ENC
    expected = [[enc[table[pid][f"{k}__stance"]] for k in CLAIMED_KEYS] for pid in ids]
    assert mat.tolist() == expected
    assert any(v != 0 for row in expected for v in row)


def test_stance_clustering_runs_with_annotation_on(claimed):
    run("cluster_papers.py", "--method", "stance", cwd=claimed)
    with open(derived(claimed, "Mini_clusters.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert all(r["cluster_stance"] != "" for r in rows)

    import hashlib
    record = json.loads(derived(claimed, "Mini_clusters.record.json")
                        .read_text(encoding="utf-8"))
    entry = record["columns"]["cluster_stance"]
    assert entry["method"] == "hdbscan"
    assert entry["space"] is None
    assert entry["input"].endswith("Mini_theses.csv")
    assert entry["input_sha256"] == hashlib.sha256(
        derived(claimed, "Mini_theses.csv").read_bytes()).hexdigest()
    assert entry["params"]["claims"] == CLAIMED_KEYS


def test_pages_list_the_stance_row_with_annotation_on(tmp_path, claimed):
    import shutil
    root = Path(shutil.copytree(claimed, tmp_path / "copy"))
    run("cluster_papers.py", "--method", "stance", cwd=root)
    run("export_paper_pages.py", cwd=root)
    assert "<td>Stance (HDBSCAN)</td>" in page_for(root, KEYS[0])


def test_stance_clustering_without_an_nli_table_is_refused(tmp_path, claimed):
    import shutil
    root = Path(shutil.copytree(claimed, tmp_path / "copy"))
    derived(root, "Mini_theses.csv").unlink()
    result = run("cluster_papers.py", "--method", "stance", cwd=root, expect=2)
    assert "no stance data to cluster" in result.stderr
    assert "classify_theses.py" in result.stderr


# ── ARTCON's corpus-local adapter ────────────────────────────────────────────

ADAPTER_CLAIMS = """
    [annotation]
    enabled = true

    [[annotation.claims]]
    key = "first"
    topic = "t1"
    pro = "P1."
    con = "C1."

    [[annotation.claims]]
    key = "second"
    topic = "t2"
    pro = "P2."
    con = "C2."

    [[annotation.sources]]
    name = "claude"
    path = "out_claude.jsonl"

    [[annotation.sources]]
    name = "fable"
    path = "out_fable.jsonl"
    """


def test_adapter_converts_legacy_shapes(tmp_path):
    artcon_annotations = load_module(REPO_ROOT / "data" / "artcon" / "artcon_annotations.py")
    cfg = cfg_from(tmp_path, ADAPTER_CLAIMS)
    (tmp_path / "claude_classifications.json").write_text(json.dumps([
        {"paper_key": "A", "thesis_id": 2, "classification": "positive",
         "reason": "r", "thesis_positive": "P2.", "thesis_negative": "C2."},
        {"paper_key": "B", "thesis_id": 1, "classification": "negative",
         "reason": "", "thesis_positive": "P1.", "thesis_negative": "C1."},
    ]), encoding="utf-8")
    (tmp_path / "claude_results.jsonl").write_text(json.dumps(
        {"paper": 0, "id": "A", "theses": {
            "1": {"output": "neutral", "justification": "j"},
            "2": {"output": "", "justification": "skipped"}}}) + "\n",
        encoding="utf-8")
    artcon_annotations.convert(cfg, printer=lambda *_: None)

    def read(name):
        return [json.loads(l) for l in (tmp_path / name).read_text().splitlines()]
    assert read("out_claude.jsonl") == [
        {"paper_id": "A", "claim": "second", "stance": "supports", "reason": "r"},
        {"paper_id": "B", "claim": "first", "stance": "opposes"}]
    assert read("out_fable.jsonl") == [
        {"paper_id": "A", "claim": "first", "stance": "neutral", "reason": "j"}]
    # …and the converted files read back through the documented schema.
    loaded = annotation.load_sources(cfg, ["A", "B"], printer=lambda *_: None)
    assert {s.name: s.data for s in loaded} == {
        "claude": {"A": {"second": ("supports", "r")}, "B": {"first": ("opposes", "")}},
        "fable": {"A": {"first": ("neutral", "j")}}}


def test_adapter_refuses_a_claim_order_the_file_contradicts(tmp_path):
    artcon_annotations = load_module(REPO_ROOT / "data" / "artcon" / "artcon_annotations.py")
    cfg = cfg_from(tmp_path, ADAPTER_CLAIMS)
    (tmp_path / "claude_classifications.json").write_text(json.dumps([
        {"paper_key": "A", "thesis_id": 1, "classification": "positive",
         "thesis_positive": "P2.", "thesis_negative": "C2."}]), encoding="utf-8")
    with pytest.raises(artcon_annotations.AdapterError, match="claim order"):
        artcon_annotations.convert(cfg, printer=lambda *_: None)


def test_artcon_toml_is_a_valid_annotated_configuration():
    cfg = load_config(REPO_ROOT / "data" / "artcon" / "artcon.toml")
    assert annotation.enabled(cfg)
    assert len(annotation.claims(cfg)) == 5
    assert [s["name"] for s in annotation.source_specs(cfg)] == [
        "nli", "claude", "gemini", "fable"]
