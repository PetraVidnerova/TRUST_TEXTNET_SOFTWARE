"""
Tests for the shipped example corpus and the repository's release hygiene
(story 10, CAP-14).

  * quickstart   → the README's offline core path, read from its "Quickstart"
                   block and run on a copy of `examples/arxiv-bibliometrics/`:
                   csv2csv → embed_tfidf → cluster_papers → topic_model
                   --tfidf → export_html → export_paper_pages, each with
                   `--config`, then index.html copied beside the graph, under
                   `HF_HUB_OFFLINE=1` and with no OpenAlex credential; every
                   stage exits 0 and writes `graph.html`, one page per paper,
                   the lexical cluster and topic columns and topic labels, all
                   under the example's own output directory, and every page's
                   back-link resolves
  * the example  → a Zotero-shaped export of 150–250 papers keyed by arXiv id,
                   and a config that disables the semantic space
  * hygiene      → no tracked file carries an absolute home path, a real
                   e-mail address or a credential; no corpus literal of the
                   reference corpus outside its declared files; no tracked file
                   is one .gitignore says must not be

Run with:
    uv run python3 -m pytest test_example_corpus.py
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from launch import command

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = Path("examples") / "arxiv-bibliometrics"
CONFIG = EXAMPLE / "corpus.toml"
OUTPUT = EXAMPLE / "output"
PREFIX = "Bibliometrics"

# The README quickstart, stage for stage (each run as
# `python3 -m corpus_network.<stage>`); the test below holds the README to it.
QUICKSTART = [
    ("csv2csv.py",),
    ("embed_tfidf.py",),
    ("cluster_papers.py",),
    ("topic_model.py", "--tfidf"),
    ("export_html.py",),
    ("export_paper_pages.py",),
]
# Its last step: the landing page the paper pages link back to.
COPY_STEP = f"cp index.html {OUTPUT.as_posix()}/"

OFFLINE_ENV = {**{k: v for k, v in os.environ.items()
                  if not k.startswith("OPENALEX")},
               "HF_HUB_OFFLINE": "1"}


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fin:
        return list(csv.DictReader(fin))


# ── The example corpus ───────────────────────────────────────────────────────

def test_example_is_a_zotero_shaped_export_keyed_by_arxiv_id():
    rows = read_csv(REPO_ROOT / EXAMPLE / "export.csv")
    assert 150 <= len(rows) <= 250
    keys = [row["Key"] for row in rows]
    assert len(set(keys)) == len(keys)
    assert all(re.fullmatch(r"\d{4}\.\d{4,5}", key) for key in keys)
    assert all(row["Title"] and row["Abstract Note"] for row in rows)


def test_example_config_is_offline_and_lexical():
    config = tomllib.loads((REPO_ROOT / CONFIG).read_text(encoding="utf-8"))
    assert config["spaces"]["semantic"]["enabled"] is False
    assert config["corpus"]["output_dir"] == "output"
    assert "openalex" not in config
    assert "annotation" not in config


# ── The quickstart ───────────────────────────────────────────────────────────

def readme_quickstart() -> list[str]:
    """The command lines of the first bash block under "## Quickstart"."""
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    section = text.split("\n## Quickstart", 1)[1].split("\n## ", 1)[0]
    block = re.search(r"```bash\n(.*?)```", section, re.S)
    assert block, "README.md's Quickstart section has no bash block"
    return [line.strip() for line in block.group(1).splitlines()
            if line.strip() and not line.strip().startswith("#")]


def test_the_readme_quickstart_is_the_one_tested():
    commands = readme_quickstart()
    assert commands[0] == "export HF_HUB_OFFLINE=1"
    assert commands[1:] == [
        " ".join(["uv run python3 -m", f"corpus_network.{Path(script).stem}", *args,
                  "--config", CONFIG.as_posix()])
        for script, *args in QUICKSTART] + [COPY_STEP]


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory):
    """The example copied into a fresh directory, and the quickstart run on it
    from that directory exactly as the README runs it from the repository."""
    root = tmp_path_factory.mktemp("quickstart")
    shutil.copytree(REPO_ROOT / EXAMPLE, root / EXAMPLE,
                    ignore=shutil.ignore_patterns("output", "__pycache__"))
    before = {p.name for p in (root / EXAMPLE).iterdir()}
    outputs = {}
    for script, *args in QUICKSTART:
        result = subprocess.run(
            [*command(script), *args,
             "--config", str(CONFIG)],
            cwd=root, capture_output=True, text=True, env=OFFLINE_ENV)
        assert result.returncode == 0, (
            f"{script} exited {result.returncode}\n--- stdout ---\n"
            f"{result.stdout}\n--- stderr ---\n{result.stderr}")
        outputs[script] = result.stdout
    shutil.copy(REPO_ROOT / "index.html", root / OUTPUT)  # COPY_STEP
    return root, before, outputs


def test_quickstart_writes_the_graph_and_one_page_per_paper(quickstart):
    root, _, _ = quickstart
    graph = (root / OUTPUT / "graph.html").read_text(encoding="utf-8")
    assert "const POOLS" in graph
    keys = {row["Key"] for row in read_csv(root / EXAMPLE / "export.csv")}
    assert {p.name for p in (root / OUTPUT / "papers").iterdir()} == \
        {f"{key}.html" for key in keys}


def test_every_paper_page_links_back_to_a_page_that_exists(quickstart):
    root, _, _ = quickstart
    for page in (root / OUTPUT / "papers").iterdir():
        link = re.search(r'<a href="([^"]+)">← Back to graph</a>',
                         page.read_text(encoding="utf-8"))
        assert link, page.name
        assert (page.parent / link.group(1)).resolve().is_file(), \
            (page.name, link.group(1))


def test_quickstart_clusters_and_topics_the_lexical_space(quickstart):
    root, _, outputs = quickstart
    table = read_csv(root / OUTPUT / f"{PREFIX}_clusters.csv")
    for column in ("cluster_tfidf", "cluster_louvain_tfidf",
                   "cluster_topic_tfidf"):
        assert column in table[0], column
        found = {int(row[column]) for row in table} - {-1}
        # Sized for its N: more than one cluster, not everything noise.
        assert len(found) >= 2, (column, found)
    labels = json.loads((root / OUTPUT / f"{PREFIX}_topic_labels_lexical.json")
                        .read_text(encoding="utf-8"))
    assert len(labels) >= 2
    assert "omitted — [spaces.semantic].enabled = false" in outputs["export_html.py"]


def test_quickstart_writes_only_under_the_example_output_dir(quickstart):
    root, before, _ = quickstart
    assert {p.name for p in (root / EXAMPLE).iterdir()} == before | {"output"}
    assert {p.name for p in root.iterdir()} == {"examples"}


# ── Release hygiene ──────────────────────────────────────────────────────────

# The files that may name the reference corpus: its configuration, its
# annotation adapter, its rerun script, its LLM classification files,
# .gitignore (which un-ignores those files by name) and README.md (whole file —
# it carries a reference-corpus section).  Tests are not
# framework code — several exercise the reference configuration on purpose —
# and are exempt as a class.
REFERENCE_CORPUS_FILES = {"data/artcon/artcon.toml", "data/artcon/artcon_annotations.py",
                          "data/artcon/regenerate_artcon.sh",
                          "data/artcon/claude_classifications.json",
                          "data/artcon/gemini_classifications.json",
                          "data/artcon/claude_results.jsonl", ".gitignore", "README.md"}
REFERENCE_CORPUS = re.compile(r"(?i)art" r"con|finned" r"tuned|artificial consciousness")

HOME_PATH = re.compile(r"/(?:home|Users)/[A-Za-z]|[A-Za-z]:\\(?:Users)\\")
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*"
                   r"\.[A-Za-z]{2,}\b")
# Reserved for documentation (RFC 2606): the only addresses a config may show.
PLACEHOLDER_DOMAINS = ("example.org", "example.com", "example.net")
SECRET = re.compile(
    r"""(?ix)
    (?:api[_-]?key|secret|token|password)\s*[=:]\s*["'][A-Za-z0-9_\-]{12,}["']
    | \bsk-[A-Za-z0-9]{20,}
    | \bgh[pousr]_[A-Za-z0-9]{30,}
    | \bhf_[A-Za-z0-9]{30,}
    """)


def tracked_files() -> list[Path]:
    try:
        listing = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT,
                                 capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [REPO_ROOT / name for name in listing.stdout.split("\0")
            if name and (REPO_ROOT / name).is_file()]


def scan(pattern: re.Pattern, *, skip=lambda path: False,
         allow=lambda match: False) -> list[str]:
    hits = []
    for path in tracked_files():
        name = path.relative_to(REPO_ROOT).as_posix()
        if skip(name):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            for match in pattern.finditer(line):
                if not allow(match):
                    hits.append(f"{name}:{number}: {match.group(0)}")
    return hits


def test_no_tracked_file_carries_a_home_path():
    assert scan(HOME_PATH) == []


def placeholder_address(match: re.Match) -> bool:
    domain = match.group(0).rsplit("@", 1)[1].lower()
    return any(domain == d or domain.endswith("." + d)
               for d in PLACEHOLDER_DOMAINS)


# README.md carries the authors' contact address on purpose; code, configs,
# scripts and every other tracked file must not carry a real one.
EMAIL_ALLOWED_FILES = {"README.md"}


def test_no_tracked_file_carries_a_real_email_address():
    assert scan(EMAIL, skip=lambda name: name in EMAIL_ALLOWED_FILES,
                allow=placeholder_address) == []


def test_no_tracked_file_carries_a_credential():
    assert scan(SECRET) == []
    names = {p.name for p in tracked_files()}
    assert "openalex_api_key.txt" not in names


def test_the_reference_corpus_is_named_only_in_its_declared_files():
    assert scan(REFERENCE_CORPUS, skip=lambda name: (
        name in REFERENCE_CORPUS_FILES
        or re.fullmatch(r"tests/test_\w+\.py", name))) == []


# A documented command: a stage run from the package, or a file run by its path.
COMMAND = re.compile(r"uv run python3 (?:-m corpus_network\.(\w+)|([\w/.-]+\.py))")


def test_every_documented_command_names_a_file_that_exists():
    found, missing = 0, []
    for path in tracked_files():
        if (path.suffix not in {".py", ".md", ".toml", ".sh"}
                or path.relative_to(REPO_ROOT).parts[0] == "tests"):
            continue            # tests assert on commands, including stale ones
        for stage, script in COMMAND.findall(path.read_text(encoding="utf-8")):
            found += 1
            target = (REPO_ROOT / "src" / "corpus_network" / f"{stage}.py" if stage
                      else REPO_ROOT / script)
            if not target.is_file():
                missing.append(f"{path.relative_to(REPO_ROOT)}: {stage or script}")
    assert found and missing == []


def test_no_tracked_file_is_one_gitignore_excludes():
    tracked_files()  # skips outside a checkout
    ignored = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--ignored", "--exclude-standard"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    assert [name for name in ignored.stdout.split("\0") if name] == []


def test_corpus_artifacts_under_data_stay_ignored():
    tracked_files()  # skips outside a checkout
    ignored = ["data/x/papers/a.html", "data/x/index.html", "data/x/y_model/w.bin",
               "data/x/y_model/a.toml", "data/x/foo.json", "data/x/graph.html",
               "data/x/helper.py", "data/x/sub/x_annotations.py"]
    kept = ["data/x/corpus.toml", "data/x/rerun.sh", "data/x/x_annotations.py"]
    result = subprocess.run(["git", "check-ignore", "--no-index", *ignored, *kept],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode in (0, 1), result.stderr
    assert sorted(result.stdout.split()) == sorted(ignored)
