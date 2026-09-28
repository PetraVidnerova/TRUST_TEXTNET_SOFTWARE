"""
Tests for the exported viewer at target scale.

Covers the I/O and edge-case matrix of story 5 on synthetic corpora only: every
embedding array here is built in memory from a seeded RNG and written into a
tmp_path, no model is loaded, no request is made, and no ARTCON artifact is
read or written.  ``export_html.py`` is run as a subprocess against a
``corpus.toml`` in that directory, exactly as a user would run it, so what is
asserted is the file that ships.

The drawing itself is the browser's: what the exporter owes the page is the
right pools, the right gates and the right constants, and that is what is
checked here.

Run with:
    uv run python3 -m pytest test_viewer_export.py
"""
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import alignment
import corpus_config
import graph_layout
import paper_identity
from corpus_config import ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parent

BASE_CONFIG = """
[corpus]
name = "Synthetic"

# Nothing is dropped in from outside a test's own directory.
[annotation]
sources = []

[source]
path = "synthetic.csv"

[source.fields]
key      = "Key"
authors  = "Author"
year     = "Publication Year"
title    = "Title"
journal  = "Publication Title"
volume   = "Volume"
issue    = "Issue"
pages    = "Pages"
doi      = "DOI"
url      = "Url"
abstract = "Abstract Note"
"""

# Everything a test appends to BASE_CONFIG opens with a table header, so it
# cannot land inside [source.fields] by accident.

# Artifact filenames for the "Synthetic" prefix, as corpus_config renders them.
SEMANTIC = "Synthetic_semantic_embeddings.npy"
FINETUNED = "Synthetic_finetuned_embeddings.npy"
LEXICAL = "Synthetic_lexical_embeddings.npy"
INDEX = "Synthetic_semantic_index.csv"


# ── a synthetic corpus on disk ───────────────────────────────────────────────

def corpus_rows(n: int) -> list[dict]:
    return [{paper_identity.ID_COLUMN: f"P{i:05d}",
             "authors": f"Author {i}", "year": str(1990 + i % 30),
             "title": f"Paper {i}", "journal": "Journal", "volume": "",
             "issue": "", "pages": "", "doi": f"10.0/{i}", "url": "",
             "abstract": f"Abstract {i}"} for i in range(n)]


def embeddings(n: int, d: int = 12, seed: int = 0, shift: float = 0.0):
    """Synthetic rows.  A positive ``shift`` crowds them together, which is how
    a test asks for a dense threshold pool without a 10,000-paper corpus."""
    return (np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)
            + np.float32(shift))


def build_corpus(root: Path, n: int, *, config: str = "", d: int = 12,
                 seed: int = 0, shift: float = 0.0, finetuned: bool = False,
                 lexical: bool = False, keywords: bool = False,
                 coupling: bool = False, coupling_density: float | None = None) -> Path:
    """Write a complete, minimal corpus into ``root``.  Returns its config path."""
    rows = corpus_rows(n)
    (root / "corpus.toml").write_text(BASE_CONFIG + textwrap.dedent(config),
                                      encoding="utf-8")
    # The source export itself is never read by the exporter, but the
    # configuration is required to name one.
    (root / "synthetic.csv").write_text("Key\n", encoding="utf-8")

    with open(root / "Synthetic.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=corpus_config.CANONICAL_FIELDS,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    paper_identity.write_index(str(root / INDEX), rows)

    # Every array gets its build record: the viewer takes each space through
    # the alignment guard, which refuses an unrecorded array.
    cfg = load_config(root / "corpus.toml")
    ids = [row[paper_identity.ID_COLUMN] for row in rows]
    arrays = [("semantic_embeddings", SEMANTIC, seed)]
    if finetuned:
        arrays.append(("finetuned_embeddings", FINETUNED, seed + 100))
    if lexical:
        arrays.append(("lexical_embeddings", LEXICAL, seed + 200))
    for key, name, array_seed in arrays:
        np.save(root / name, embeddings(n, d, array_seed, shift))
        alignment.write_build_record(cfg, key, ids, source="test")

    if keywords:
        with open(root / "Synthetic_keywords.csv", "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[paper_identity.ID_COLUMN,
                                                   "title", "keywords"])
            writer.writeheader()
            for i, row in enumerate(rows):
                writer.writerow({paper_identity.ID_COLUMN: row[paper_identity.ID_COLUMN],
                                 "title": row["title"],
                                 "keywords": f"kw{i % 7}; kw{i % 11}; kw{i % 3}"})
    if coupling:
        rng = np.random.default_rng(seed + 7)
        density = (coupling_density if coupling_density is not None
                   else min(0.02, 40 / max(n, 1)))
        upper = sp.random(n, n, density=density, format="coo",
                          random_state=int(rng.integers(1 << 30)))
        upper.data = np.rint(upper.data * 9 + 1)
        upper = sp.triu(upper.tocsr(), k=1)
        sp.save_npz(root / "Synthetic_coupling.npz",
                    (upper + upper.T).tocsr().astype(np.int32))
        # The viewer takes the matrix through the alignment guard too.
        alignment.write_build_record(cfg, "coupling_npz", ids, source="test")
    return root / "corpus.toml"


def export(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Run export_html.py in ``root``, as a user would."""
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "export_html.py"),
         "--config", "corpus.toml", *args],
        cwd=root, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
    assert result.returncode == 0, result.stdout + result.stderr
    return result


# ── reading the exported page back ───────────────────────────────────────────

def _const(html: str, name: str):
    match = re.search(rf"const {name}\s*=\s*", html)
    assert match, f"{name} is not in the exported page"
    return json.JSONDecoder().raw_decode(html, match.end())[0]


def _options(html: str):
    match = re.search(r"var options = (?=\{)", html)
    assert match, "the vis.js options are not in the exported page"
    return json.JSONDecoder().raw_decode(html, match.end())[0]


def _dataset(html: str, name: str):
    match = re.search(rf"{name} = window\.vis\w+ = new vis\.DataSet\(", html)
    assert match, f"the {name} DataSet is not in the exported page"
    return json.JSONDecoder().raw_decode(html, match.end())[0]


class Page:
    """The exported file, as the assertions want to talk about it."""

    def __init__(self, path: Path):
        self.path = path
        self.html = path.read_text(encoding="utf-8")
        self.pools = _const(self.html, "POOLS")
        self.notes = _const(self.html, "MODE_NOTES")
        self.frozen = _const(self.html, "LAYOUT_FROZEN")
        self.max_display = _const(self.html, "MAX_DISPLAY_EDGES")
        self.options = _options(self.html)
        self.nodes = _dataset(self.html, "nodes")
        self.pyvis_edges = _dataset(self.html, "edges")

    @property
    def size(self) -> int:
        return self.path.stat().st_size


def exported(root: Path, n: int, *, args=(), **kwargs) -> Page:
    build_corpus(root, n, **kwargs)
    export(root, *args)
    return Page(root / "graph.html")


# ── the matrix ───────────────────────────────────────────────────────────────

def test_small_corpus_ships_no_coordinates_and_leaves_physics_alone(tmp_path):
    """N below layout_min_nodes: no coordinates, physics and controls as today."""
    page = exported(tmp_path, 40, config="[viewer]\nlayout_min_nodes = 500\n")
    assert page.frozen is False
    assert all("x" not in node and "y" not in node for node in page.nodes)
    assert page.options["physics"].get("enabled", True) is True
    assert not (tmp_path / "Synthetic_layout.csv").exists()
    # The physics toggle starts where it always did.
    assert "⏸ Freeze" in page.html


def test_large_corpus_ships_coordinates_and_opens_frozen(tmp_path):
    """N at or above the gate: coordinates embedded, physics off at load."""
    page = exported(tmp_path, 60, config="[viewer]\nlayout_min_nodes = 60\n")
    assert page.frozen is True
    assert len(page.nodes) == 60
    assert all(isinstance(node.get("x"), (int, float))
               and isinstance(node.get("y"), (int, float)) for node in page.nodes)
    # pyvis is told the physics is off, so it also stops emitting its loading bar.
    assert page.options["physics"]["enabled"] is False
    # "Resume" is what turns it back on.
    assert "▶ Resume" in page.html
    assert (tmp_path / "Synthetic_layout.csv").exists()


def test_a_knn_pool_is_ranked_not_thresholded(tmp_path):
    """strategy = "knn": the pool's own quantiles, its own floor, no empty step."""
    page = exported(tmp_path, 80, config="""
        [spaces.semantic]
        strategy = "knn"
        knn_k = 5
        """)
    pool = page.pools["sim"]
    weights = [w for _, _, w in pool["edges"]]
    assert pool["ranked"] is True
    assert "kNN" in pool["label"] and "k=5" in pool["label"]

    # Normalisation is against the pool's own minimum, so (w - min) / range is
    # never negative — which is exactly what a threshold viewer got wrong.
    assert pool["min"] == pytest.approx(min(weights))
    assert pool["range"] > 0
    assert all((w - pool["min"]) / pool["range"] >= 0 for w in weights)

    # Every step draws something, and the steps are ascending and distinct.
    assert pool["steps"] == sorted(set(pool["steps"]))
    for step in pool["steps"]:
        assert any(w >= step for w in weights), f"step {step} draws nothing"

    # It opens at a middle step — a ranked space that opened on every edge it
    # holds would not be the same page as a thresholded one opening on a cut —
    # and the whole pool is still one click away at the lowest step.
    assert pool["default"] == pool["steps"][len(pool["steps"]) // 2]
    assert pool["default"] > pool["steps"][0]
    assert pool["steps"][0] <= min(weights), "the lowest step must hold the pool"


def test_a_knn_pool_does_not_borrow_the_spaces_viewer_steps(tmp_path):
    """The configured steps describe a threshold graph that was never built."""
    page = exported(tmp_path, 80, config="""
        [spaces.semantic]
        strategy = "knn"
        knn_k = 5
        viewer_steps = [0.92, 0.93, 0.94]
        viewer_min = 0.92
        """)
    pool = page.pools["sim"]
    assert pool["steps"] != [0.92, 0.93, 0.94]
    assert pool["min"] != 0.92


def test_a_pool_over_the_display_budget_is_drawn_strongest_first(tmp_path):
    """Displayed edges above max_display_edges: X of Y, strongest first."""
    page = exported(tmp_path, 60, shift=3.0, config="""
        [viewer]
        max_display_edges = 250
        """)
    assert page.max_display == 250
    # The pool really is bigger than the budget, so the path is reachable.
    assert len(page.pools["sim"]["edges"]) > 250
    # The page draws the strongest edges up to the budget and says so.
    assert "sort((a, b) => b[2] - a[2])" in page.html
    assert '" of "' in page.html
    # …and the reader can lower it without re-exporting.
    assert 'id="edge-budget-select"' in page.html
    assert "buildBudgetOptions" in page.html


# ── what the page actually draws ─────────────────────────────────────────────
#
# The two budget rows of the matrix are client-side behaviour: which edges the
# page draws, and what it draws after the reader lowers the control.  Asserting
# that the source contains a sort comparator would pass on code that never runs,
# so the injected script is run for real — in Node, against a DOM stub small
# enough to read (the script touches getElementById, createElement, classList
# and three vis.js objects, and nothing else).  Skipped where Node is absent;
# every other test in this file covers what the exporter writes, which is the
# part that must hold everywhere.

NODE = shutil.which("node")

HARNESS = r"""
const fs = require("fs");
const vm = require("vm");

const scriptText = fs.readFileSync(process.argv[2], "utf8");
const budget = Number(process.argv[3]);
const mode = process.argv[4] || "";
const nodes = JSON.parse(fs.readFileSync(process.argv[5], "utf8"));

function makeEl(id) {
  return {
    id, style: {}, innerHTML: "", textContent: "", value: "", children: [],
    classList: {add() {}, remove() {}, toggle() {}, contains() { return false; }},
    // The page hides a control's label through it; a bare stub is enough.
    previousElementSibling: {style: {}},
    listeners: {},
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    appendChild(child) { this.children.push(child); },
  };
}

const els = {};
let drawn = [];
globalThis.document = {
  getElementById(id) { return els[id] || (els[id] = makeEl(id)); },
  createElement() { return makeEl(null); },
};
// A DataSet that really holds the exported nodes, so what applyTooltips writes
// back can be read: a stub that forgets its nodes cannot tell a missing tooltip
// from a wrong one.
const nodeById = new Map(nodes.map(n => [n.id, Object.assign({}, n)]));
globalThis.window = {
  visNodes: {
    forEach(cb) { nodeById.forEach(n => cb(n)); },
    update(updates) {
      updates.forEach(u => Object.assign(nodeById.get(u.id) || {}, u));
    },
  },
  // What the page draws, as it draws it — whole edge objects, since width,
  // colour, length and title are the encoding, not decoration.
  visEdges: {clear() { drawn = []; }, add(edges) { drawn = edges; }},
  visNetwork: {on() {}, setOptions() {}, stabilize() {}, fit() { fitted += 1; }},
};
let fitted = 0;

// The page draws its own first view as the script runs.
vm.runInThisContext(scriptText);
const atLoad = {edges: drawn, count: els["edge-count"].textContent, fitted};

// The mode the reader picks, if this run is about one.
let afterMode = null;
if (mode) {
  vm.runInThisContext(`switchMode(${JSON.stringify(mode)})`);
  afterMode = {edges: drawn, count: els["edge-count"].textContent, mode};
}

// Then the reader lowers "edges drawn".
const select = els["edge-budget-select"];
if (!select.listeners.change) throw new Error("nothing listens to the selector");
select.value = String(budget);
select.listeners.change.forEach(fn => fn.call(select));
const afterLowering = {edges: drawn, count: els["edge-count"].textContent,
                       offered: select.children.map(o => Number(o.value))};

console.log(JSON.stringify({
  atLoad, afterMode, afterLowering,
  tooltips: Object.fromEntries(
    [...nodeById].map(([id, n]) => [String(id), n.title || ""])),
}));
"""


def _injected_script(html: str) -> str:
    """The script this exporter injects — not pyvis's, which needs a browser."""
    start = html.rindex("<script>", 0, html.index("const POOLS"))
    return html[start + len("<script>"):html.index("</script>", start)]


def run_in_node(page: Page, tmp_path: Path, budget: int, mode: str = "") -> dict:
    """Run the injected script and report what it drew, before and after."""
    script = tmp_path / "injected.js"
    script.write_text(_injected_script(page.html), encoding="utf-8")
    harness = tmp_path / "harness.js"
    harness.write_text(HARNESS, encoding="utf-8")
    nodes = tmp_path / "nodes.json"
    nodes.write_text(json.dumps(page.nodes), encoding="utf-8")
    result = subprocess.run(
        [NODE, str(harness), str(script), str(budget), mode, str(nodes)],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def drawn_pairs(drew) -> list[tuple[int, int]]:
    return [(e["from"], e["to"]) for e in drew["edges"]]


def weakest_drawn_beats_strongest_left_out(pool, drew) -> None:
    """A budget must cost the weakest edges, not an arbitrary slice."""
    weights = {(e[0], e[1]): e[2] for e in pool["edges"]
               if e[2] >= pool["default"]}
    taken = set(drawn_pairs(drew))
    assert taken <= set(weights), "an edge was drawn that is not in the pool"
    left_out = set(weights) - taken
    if left_out:
        assert min(weights[p] for p in taken) >= max(weights[p] for p in left_out)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_draws_the_strongest_edges_up_to_the_budget(tmp_path):
    """Displayed edges above max_display_edges: X of Y, strongest first."""
    page = exported(tmp_path, 60, shift=3.0, config="""
        [viewer]
        max_display_edges = 250
        """)
    passing = [e for e in page.pools["sim"]["edges"]
               if e[2] >= page.pools["sim"]["default"]]
    assert len(passing) > 250, "the budget is not reached, so nothing is proven"

    drew = run_in_node(page, tmp_path, 250)["atLoad"]
    assert len(drew["edges"]) == 250
    assert drew["count"] == f"250 of {len(passing):,} edges"
    weakest_drawn_beats_strongest_left_out(page.pools["sim"], drew)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_reader_can_lower_the_budget_without_re_exporting(tmp_path):
    """The "edges drawn" selector redraws from the same pool, strongest first."""
    page = exported(tmp_path, 60, shift=3.0, config="""
        [viewer]
        max_display_edges = 250
        """)
    passing = [e for e in page.pools["sim"]["edges"]
               if e[2] >= page.pools["sim"]["default"]]

    # Whatever the control actually offers below the exported budget — a value
    # the reader cannot choose proves nothing about the control.
    offered = run_in_node(page, tmp_path, page.max_display)["afterLowering"]["offered"]
    lower = [v for v in offered if v < page.max_display]
    assert lower, "the selector offers no way to draw less than the export does"

    drew = run_in_node(page, tmp_path, min(lower))["afterLowering"]
    assert len(drew["edges"]) == min(lower)
    assert drew["count"] == f"{min(lower):,} of {len(passing):,} edges"
    weakest_drawn_beats_strongest_left_out(page.pools["sim"], drew)
    # The selector never offers more than the file was exported with.
    assert max(offered) == page.max_display


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_pool_within_the_budget_is_drawn_whole_and_counted_plainly(tmp_path):
    """Below the budget the count says "N edges" — as it always did."""
    page = exported(tmp_path, 40, shift=3.0)
    passing = [e for e in page.pools["sim"]["edges"]
               if e[2] >= page.pools["sim"]["default"]]
    assert 0 < len(passing) < page.max_display

    drew = run_in_node(page, tmp_path, 100000)["atLoad"]
    assert len(drew["edges"]) == len(passing)
    assert drew["count"] == f"{len(passing):,} edges"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_node_gets_its_own_tooltip_at_load(tmp_path):
    """The tooltip moved out of the node data; the page must rebuild it."""
    page = exported(tmp_path, 12, shift=3.0)
    assert all("title" not in node for node in page.nodes), \
        "the exporter is still shipping tooltips it no longer needs to"

    tooltips = run_in_node(page, tmp_path, 100000)["tooltips"]
    meta = _const(page.html, "NODE_META")
    assert len(tooltips) == len(page.nodes)
    for node_id, meta_row in meta.items():
        assert tooltips[node_id] == (
            f"<b>{meta_row['title']}</b><br>{meta_row['authors']}"
            f"<br>Year: {meta_row['year']}<br>DOI: {meta_row['doi']}")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_refused_space_leaves_a_page_that_still_draws(tmp_path):
    """The opening mode is whichever pool survived, not the one that was refused."""
    root = tmp_path
    build_corpus(root, 60, shift=3.0, lexical=True, config="""
        [viewer]
        max_embedded_edges = 1000
        [spaces.semantic]
        viewer_min = -1.0
        [spaces.lexical]
        strategy = "knn"
        knn_k = 3
        """)
    export(root)
    page = Page(root / "graph.html")
    assert "sim" not in page.pools and page.pools["tfidf"]["edges"]

    drew = run_in_node(page, tmp_path, 100000)["atLoad"]
    assert drew["edges"], "a refused space left the page with nothing to draw"
    # …and what it drew is the surviving pool, not something else.
    assert set(drawn_pairs(drew)) <= {(e[0], e[1])
                                      for e in page.pools["tfidf"]["edges"]}


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_count_pool_still_encodes_its_count_in_width_and_title(tmp_path):
    """Four per-mode edge builders became one; the encodings must survive it."""
    page = exported(tmp_path, 40, shift=3.0, keywords=True)
    assert page.pools["kw"]["edges"], "no keyword pool to inspect"

    drew = run_in_node(page, tmp_path, 100000, mode="kw")["afterMode"]
    assert drew["edges"]
    weights = {(e[0], e[1]): e[2] for e in page.pools["kw"]["edges"]}
    for edge in drew["edges"]:
        shared = weights[(edge["from"], edge["to"])]
        assert edge["title"] == f"shared keywords: {shared}"
        assert edge["color"]["color"] == page.pools["kw"]["color"]
    # Width grows with the count — the encoding a shared `makeEdge` could drop.
    widths = {weights[(e["from"], e["to"])]: e["width"] for e in drew["edges"]}
    assert len(set(widths.values())) > 1, "every keyword edge is the same width"
    assert sorted(widths) == sorted(widths, key=lambda w: widths[w])


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_similarity_pool_keeps_its_own_title_and_length(tmp_path):
    """The lexical pool's hover text and its length scale are its own."""
    page = exported(tmp_path, 40, shift=3.0, lexical=True)

    drew = run_in_node(page, tmp_path, 100000, mode="tfidf")["afterMode"]
    assert drew["edges"]
    weights = {(e[0], e[1]): e[2] for e in page.pools["tfidf"]["edges"]}
    for edge in drew["edges"]:
        weight = weights[(edge["from"], edge["to"])]
        assert edge["title"] == f"TF-IDF cosine: {weight:.3f}"
        assert edge["width"] == 4, "a similarity edge's width carries nothing"
        assert edge["length"] >= 1, "a length below 1 would collapse the graph"
    # Length is the pool's own normalisation, computed here rather than
    # described: stronger similarity draws papers closer, and nothing above the
    # pool's top — the lexical scale's "very close" — is drawn closer still.
    pool = page.pools["tfidf"]
    for edge in drew["edges"]:
        weight = weights[(edge["from"], edge["to"])]
        nd = 1 - min(1.0, max(0.0, (weight - pool["min"]) / pool["range"]))
        assert edge["length"] == pytest.approx(max(1.0, nd * nd * 400))


def test_a_threshold_pool_over_the_embed_budget_refuses_that_space(tmp_path):
    """Pool above max_embedded_edges: that space is refused by name, the rest export."""
    root = tmp_path
    build_corpus(root, 60, shift=3.0, lexical=True, config="""
        [viewer]
        max_embedded_edges = 1000
        [spaces.semantic]
        viewer_min = -1.0
        [spaces.lexical]
        strategy = "knn"
        knn_k = 3
        """)
    result = export(root)
    page = Page(root / "graph.html")

    assert "sim" not in page.pools, "a refused space must not be embedded"
    assert "sim" in page.notes
    assert 'strategy = "knn"' in page.notes["sim"]
    assert "max_embedded_edges" in page.notes["sim"]
    assert "refused" in result.stdout
    # Other spaces are still exported.
    assert page.pools["tfidf"]["edges"], "the lexical space should still be there"


def test_a_coupling_pool_over_the_embed_budget_is_omitted(tmp_path):
    """Below the node gate, the coupling pool still answers to the embed budget."""
    root = tmp_path
    build_corpus(root, 60, coupling=True, coupling_density=0.3, config="""
        [viewer]
        max_embedded_edges = 100
        [spaces.semantic]
        viewer_min = 0.999
        """)
    result = export(root)
    page = Page(root / "graph.html")

    assert "cp" not in page.pools, "an over-budget coupling pool was embedded"
    assert "max_embedded_edges" in page.notes["cp"]
    assert "pairs" in page.notes["cp"]
    assert "omitted" in result.stdout


def test_keyword_and_coupling_modes_are_gated_at_scale(tmp_path):
    """N above quadratic_max_nodes: both modes omitted, with the reason stated."""
    root = tmp_path
    build_corpus(root, 40, keywords=True, coupling=True, config="""
        [viewer]
        quadratic_max_nodes = 10
        """)
    result = export(root)
    page = Page(root / "graph.html")

    assert "kw" not in page.pools and "cp" not in page.pools
    for mode in ("kw", "cp"):
        assert "quadratic_max_nodes" in page.notes[mode]
        assert page.notes[mode] in result.stdout
    # The reason reaches the page, not just the terminal.
    assert "mode-notes" in page.html


def test_below_the_gate_keyword_and_coupling_modes_are_still_there(tmp_path):
    page = exported(tmp_path, 40, keywords=True, coupling=True)
    assert page.pools["kw"]["edges"] and page.pools["cp"]["edges"]
    # Neither is gated, so neither is explained away.  The spaces this fixture
    # does not build are a different matter: a mode that is missing always says
    # why, and "the lexical space is not built" is as much a reason as a gate.
    assert "kw" not in page.notes and "cp" not in page.notes
    assert set(page.notes) <= {"sim", "sim_ft", "tfidf"}


# ── what the file no longer carries ──────────────────────────────────────────

def test_the_page_draws_its_own_first_view(tmp_path):
    """No pyvis edge DataSet: the page builds the first view from the pools."""
    page = exported(tmp_path, 40, shift=3.0)
    assert page.pyvis_edges == []
    assert "applyEdges();" in page.html
    assert page.pools["sim"]["edges"], "the compact pool is what is shipped"


def test_node_tooltips_are_built_from_node_meta_not_duplicated(tmp_path):
    page = exported(tmp_path, 40)
    assert all("title" not in node for node in page.nodes)
    meta = _const(page.html, "NODE_META")
    assert meta["0"]["title"] == "Paper 0"
    assert "applyTooltips" in page.html


def test_nodes_colours_and_labels_are_unchanged(tmp_path):
    page = exported(tmp_path, 40)
    assert [node["id"] for node in page.nodes] == list(range(40))
    assert [node["label"] for node in page.nodes] == [str(1990 + i % 30) for i in range(40)]
    assert all(node["size"] == 12 and node["color"].startswith("#")
               for node in page.nodes)


# ── year colours ─────────────────────────────────────────────────────────────

BLUE, ORANGE = "#1e64dc", "#fa281e"          # year_min, year_max


def _colour_by_year(page: Page) -> dict[str, set[str]]:
    by_year: dict[str, set[str]] = {}
    for node in page.nodes:
        by_year.setdefault(node["label"], set()).add(node["color"])
    return by_year


def test_unset_years_span_the_corpus_own_range(tmp_path):
    """No [viewer] years: the oldest paper is blue, the newest orange."""
    page = exported(tmp_path, 40)                # years 1990 … 2019
    by_year = _colour_by_year(page)
    assert by_year["1990"] == {BLUE}
    assert by_year["2019"] == {ORANGE}


def test_configured_years_drive_the_colours(tmp_path):
    page = exported(tmp_path, 40, config="[viewer]\nyear_min = 2000\nyear_max = 2010\n")
    by_year = _colour_by_year(page)
    assert by_year["2000"] == {BLUE}
    assert by_year["2010"] == {ORANGE}
    assert by_year["1990"] == {BLUE}             # clamped below the range
    assert by_year["2019"] == {ORANGE}           # clamped above it


def test_a_corpus_of_one_year_exports(tmp_path):
    build_corpus(tmp_path, 40)
    with open(tmp_path / INDEX, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    for row in rows:
        row["year"] = "2001"
    with open(tmp_path / INDEX, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    export(tmp_path)
    page = Page(tmp_path / "graph.html")
    assert _colour_by_year(page) == {"2001": {BLUE}}


# ── the layout cache ─────────────────────────────────────────────────────────

def test_the_layout_cache_is_keyed_by_paper_id(tmp_path):
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG, encoding="utf-8")
    cfg = load_config(cwd=tmp_path)
    ids = [f"P{i:03d}" for i in range(12)]
    coords = np.arange(24, dtype=np.float64).reshape((12, 2))
    path = graph_layout.layout_path(cfg, "semantic")
    graph_layout.write_cache(path, ids, coords)

    header = Path(path).read_text(encoding="utf-8").splitlines()[0]
    assert header == f"{paper_identity.ID_COLUMN},x,y"
    assert np.allclose(graph_layout.read_cache(path, ids), coords)
    # Row order is not what makes it usable: a reordered corpus still hits.
    shuffled = list(reversed(ids))
    assert np.allclose(graph_layout.read_cache(path, shuffled), coords[::-1])


def test_a_cache_that_is_not_this_corpus_is_recomputed(tmp_path):
    """Cache absent, or its paper_ids differ: recomputed and rewritten."""
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG, encoding="utf-8")
    cfg = load_config(cwd=tmp_path)
    path = graph_layout.layout_path(cfg, "semantic")
    ids = [f"P{i:03d}" for i in range(12)]
    assert graph_layout.read_cache(path, ids) is None, "no cache is a miss"

    graph_layout.write_cache(path, ids, np.zeros((12, 2)))
    assert graph_layout.read_cache(path, ids + ["P999"]) is None, "a new paper is a miss"
    assert graph_layout.read_cache(path, ids[:-1]) is None, "a dropped paper is a miss"
    assert graph_layout.read_cache(path, [f"Q{i:03d}" for i in range(12)]) is None

    # And a miss is rewritten wholesale, not patched: the cache that did not
    # cover this corpus is gone, replaced by one that does.
    other = [f"Q{i:03d}" for i in range(12)]
    coords, how = graph_layout.coordinates(cfg, "semantic", embeddings(12, d=8, seed=3),
                                           other, printer=lambda *_: None)
    assert "cache" not in how
    assert graph_layout.read_cache(path, ids) is None
    assert np.allclose(graph_layout.read_cache(path, other), coords, atol=0.01)


def test_the_layout_does_not_depend_on_the_corpus_row_order(tmp_path):
    """Laid out in canonical paper_id order: a shuffle moves no paper."""
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG, encoding="utf-8")
    cfg = load_config(cwd=tmp_path)
    n = 40
    emb = embeddings(n, d=8, seed=5)
    ids = [f"P{i:03d}" for i in range(n)]

    straight, _ = graph_layout.compute_coordinates(emb, ids, n_neighbors=5,
                                                   printer=lambda *_: None)
    order = np.random.default_rng(1).permutation(n)
    shuffled, _ = graph_layout.compute_coordinates(
        emb[order], [ids[i] for i in order], n_neighbors=5, printer=lambda *_: None)
    assert np.allclose(straight[order], shuffled, atol=1e-6)


def test_too_few_papers_to_lay_out_still_get_a_position(tmp_path):
    for n in (0, 1, 2):
        coords, how = graph_layout.compute_coordinates(
            embeddings(max(n, 1), d=4)[:n], [f"P{i}" for i in range(n)],
            printer=lambda *_: None)
        assert coords.shape == (n, 2)
        assert "ring" in how
        assert np.isfinite(coords).all()


def test_an_unusable_cache_is_a_miss_not_a_crash(tmp_path):
    path = str(tmp_path / "layout.csv")
    ids = ["A", "B"]
    for body in ("", "paper_id,x,y\n", "paper_id,x,y\nA,1,2\n",
                 "paper_id,x,y\nA,1,2\nA,3,4\n", "paper_id,x,y\nA,1,2\nB,nan,4\n",
                 "paper_id,x,y\nA,1,2\nB,left,4\n", "nonsense\n"):
        Path(path).write_text(body, encoding="utf-8")
        assert graph_layout.read_cache(path, ids) is None, body


# ── configuration ────────────────────────────────────────────────────────────

def test_the_defaults_leave_a_small_corpus_exactly_as_it_was(tmp_path):
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG, encoding="utf-8")
    cfg = load_config(cwd=tmp_path)
    # Every gate sits above ARTCON's 704 papers and its densest pool (98,632
    # semantic edges at viewer_min), so none of them fires for it.
    assert cfg.get("viewer.layout_min_nodes") > 704
    assert cfg.get("viewer.quadratic_max_nodes") > 704
    assert cfg.get("viewer.max_display_edges") == 100000 > 98632
    assert cfg.get("viewer.max_embedded_edges") > 98632


@pytest.mark.parametrize("body,key", [
    ("[viewer]\nlayout_min_nodes = 0\n", "layout_min_nodes"),
    ("[viewer]\nmax_display_edges = -1\n", "max_display_edges"),
    ('[viewer]\nmax_embedded_edges = "lots"\n', "max_embedded_edges"),
    ("[viewer]\nquadratic_max_nodes = 2.5\n", "quadratic_max_nodes"),
    ("[viewer]\nlayout_n_neighbors = true\n", "layout_n_neighbors"),
    ("[viewer]\nlayout_random_state = -1\n", "layout_random_state"),
    ('[viewer]\nlayout_min_dist = "near"\n', "layout_min_dist"),
    ("[viewer]\nlayout_scale = 0\n", "layout_scale"),
    ('[viewer]\nkeyword_steps = "1,2,3"\n', "keyword_steps"),
    ("[viewer]\nkeyword_graph_min_docs = 0\n", "keyword_graph_min_docs"),
    ('[viewer]\nkeyword_graph_min_cooccurrence = "two"\n',
     "keyword_graph_min_cooccurrence"),
])
def test_a_bad_viewer_knob_is_refused_naming_the_key(tmp_path, body, key):
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG + body, encoding="utf-8")
    with pytest.raises(ConfigError) as exc:
        load_config(cwd=tmp_path)
    assert key in str(exc.value)


def test_a_misspelt_viewer_key_is_warned_about(tmp_path, capsys):
    (tmp_path / "corpus.toml").write_text(
        BASE_CONFIG + "[viewer]\nmax_displayed_edges = 10\n", encoding="utf-8")
    load_config(cwd=tmp_path)
    assert "max_displayed_edges" in capsys.readouterr().err


def test_every_space_has_its_own_layout_cache(tmp_path):
    (tmp_path / "corpus.toml").write_text(BASE_CONFIG, encoding="utf-8")
    cfg = load_config(cwd=tmp_path)
    paths = {space: graph_layout.layout_path(cfg, space)
             for space in graph_layout.LAYOUT_ARTIFACTS}
    assert len(set(paths.values())) == len(paths), paths
    with pytest.raises(ConfigError):
        graph_layout.layout_path(cfg, "coupling")


# ── target scale ─────────────────────────────────────────────────────────────

def test_ten_thousand_papers_export_to_a_file_a_browser_can_open(tmp_path):
    """The SPEC's target: 10,000 papers, all three spaces ranked.

    Under 20 MB, carrying its own layout, with no threshold pool and no
    quadratic loop computed anywhere along the way.  Slow — it is the
    acceptance criterion, and it is measured rather than assumed.
    """
    root = tmp_path
    build_corpus(root, 10_000, d=16, keywords=True, coupling=True, config="""
        [viewer]
        layout_n_neighbors = 10
        [spaces.semantic]
        strategy = "knn"
        knn_k = 10
        [spaces.finetuned]
        strategy = "knn"
        knn_k = 10
        [spaces.lexical]
        strategy = "knn"
        knn_k = 10
        """, finetuned=True, lexical=True)
    result = export(root)
    page = Page(root / "graph.html")

    assert page.size < 20 * 1024 * 1024, f"{page.size / 1e6:.1f} MB"
    assert page.frozen is True
    assert len(page.nodes) == 10_000
    assert all("x" in node and "y" in node for node in page.nodes)
    assert (root / "Synthetic_layout.csv").exists()

    # Every similarity pool is the ranked one, bounded by k.
    for key in ("sim", "sim_ft", "tfidf"):
        pool = page.pools[key]
        assert pool["ranked"] is True
        assert 0 < len(pool["edges"]) <= 10 * 10_000
    assert "threshold >=" not in result.stdout, "a threshold pool was computed"

    # The pairwise keyword loop and the unbounded coupling pool never ran.
    assert "kw" not in page.pools and "cp" not in page.pools
    for mode in ("kw", "cp"):
        assert "quadratic_max_nodes" in page.notes[mode]


if __name__ == "__main__":                                       # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))


# ── the annotation plugin's overlay and panel section, run for real ──────────

ANNOTATED = BASE_CONFIG.replace("[annotation]\nsources = []\n", """[annotation]
enabled = true

[[annotation.claims]]
key = "alpha"
topic = "whether alpha holds"
pro = "Alpha holds."
con = "Alpha fails."

[[annotation.claims]]
key = "beta"
topic = "whether beta holds"
pro = "Beta holds."
con = "Beta fails."

[[annotation.sources]]
name = "reader"
label = "Reader"
path = "reader.jsonl"
""")

ANNOTATION_HARNESS = HARNESS[:HARNESS.index("// The page draws its own first view")] + r"""
vm.runInThisContext(scriptText);
const pick = (id, value) => {
  const el = els[id];
  if (!el.listeners.change) throw new Error("nothing listens to " + id);
  el.value = value;
  el.listeners.change.forEach(fn => fn.call(el));
};
pick("clf-source-select", process.argv[6]);
pick("clf-claim-select", process.argv[7]);
const colours = Object.fromEntries(
  [...nodeById].map(([id, n]) => [String(id), {color: n.color, size: n.size}]));
vm.runInThisContext("showPaperPanel(" + process.argv[8] + ")");
console.log(JSON.stringify({colours,
  legend: els["clf-legend"].style.display,
  panel: els["paper-panel-clf-body"].innerHTML}));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_annotation_overlay_colours_nodes_and_fills_the_panel(tmp_path):
    n = 12
    build_corpus(tmp_path, n)
    (tmp_path / "corpus.toml").write_text(ANNOTATED, encoding="utf-8")
    stances = ("supports", "opposes", "neutral")
    # Paper 11 has no record for "alpha": it must read as neutral.
    records = [{"paper_id": f"P{i:05d}", "claim": "alpha", "stance": stances[i % 3],
                "reason": f"why {i}"} for i in range(n - 1)]
    records += [{"paper_id": f"P{i:05d}", "claim": "beta",
                 "stance": stances[(i + 1) % 3]} for i in range(n)]
    (tmp_path / "reader.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    export(tmp_path)
    page = Page(tmp_path / "graph.html")
    colour = {s: v for s, v in (("supports", "#44dd88"), ("opposes", "#ff4455"),
                                ("neutral", "#333348"))}

    (tmp_path / "harness.js").write_text(ANNOTATION_HARNESS, encoding="utf-8")
    (tmp_path / "injected.js").write_text(_injected_script(page.html), encoding="utf-8")
    (tmp_path / "nodes.json").write_text(json.dumps(page.nodes), encoding="utf-8")
    result = subprocess.run(
        [NODE, str(tmp_path / "harness.js"), str(tmp_path / "injected.js"), "0", "",
         str(tmp_path / "nodes.json"), "reader", "alpha", "0"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    out = json.loads(result.stdout)

    assert out["legend"] == "block"
    for i in range(n):
        expected = stances[i % 3] if i < n - 1 else "neutral"
        got = out["colours"][str(i)]
        assert got["color"]["background"] == colour[expected], i
        assert got["size"] == (8 if expected == "neutral" else 16), i

    # Paper 0's panel: one row per claim, its stance and its reason.
    panel = out["panel"]
    assert "Alpha holds. / Alpha fails." in panel
    assert "Beta holds. / Beta fails." in panel
    assert ">supports</span>" in panel and ">opposes</span>" in panel
    assert "why 0" in panel


# ── joins on paper_id, never by row (story 9c) ───────────────────────────────

def _read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


KEYWORDS = "Synthetic_keywords.csv"


def test_reordered_keywords_give_the_same_keyword_edges(tmp_path):
    page = exported(tmp_path, 40, keywords=True)
    straight = page.pools["kw"]["edges"]
    assert straight

    fields, rows = _read_csv(tmp_path / KEYWORDS)
    order = np.random.default_rng(3).permutation(len(rows))
    _write_csv(tmp_path / KEYWORDS, fields, [rows[i] for i in order])
    export(tmp_path)
    assert Page(tmp_path / "graph.html").pools["kw"]["edges"] == straight


def _drop_last(fields, rows):
    return fields, rows[:-1]


def _add_stranger(fields, rows):
    return fields, rows + [{**rows[0], paper_identity.ID_COLUMN: "P99999"}]


def _duplicate(fields, rows):
    rows[1] = {**rows[1], paper_identity.ID_COLUMN: rows[0][paper_identity.ID_COLUMN]}
    return fields, rows


def _no_id_column(fields, rows):
    return [f for f in fields if f != paper_identity.ID_COLUMN], rows


@pytest.mark.parametrize("damage,problem", [
    (_drop_last, "missing from it"),
    (_add_stranger, "not in the index"),
    (_duplicate, "more than one row"),
    (_no_id_column, f"no {paper_identity.ID_COLUMN} column"),
])
def test_keywords_that_are_not_this_corpus_omit_the_mode(tmp_path, damage, problem):
    build_corpus(tmp_path, 40, keywords=True)
    fields, rows = damage(*_read_csv(tmp_path / KEYWORDS))
    _write_csv(tmp_path / KEYWORDS, fields, rows)
    result = export(tmp_path)                         # exit 0: a mode, not a run
    page = Page(tmp_path / "graph.html")
    assert "kw" not in page.pools
    assert problem in page.notes["kw"]
    assert "extract_keywords.py" in page.notes["kw"]
    assert page.notes["kw"] in result.stdout


def test_keywords_cannot_be_joined_to_an_index_without_identifiers(tmp_path):
    """No verified index ids: no join, and the reason says so."""
    build_corpus(tmp_path, 4, keywords=True)
    probe = ("import export_html\n"
             "sets, problem = export_html.keyword_sets("
             "[{'paper_id': 'P00000', 'keywords': 'a'}], ['paper_id', 'keywords'], [])\n"
             "print(sets is None, problem)\n")
    result = subprocess.run(
        [sys.executable, "-c", probe, "--config", "corpus.toml"], cwd=tmp_path,
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)})
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("True ")
    assert "no verified paper_id" in result.stdout


def _coupling_unrecorded(root, cfg, ids):
    os.remove(cfg.artifact("coupling_record"))


def _coupling_other_order(root, cfg, ids):
    alignment.write_build_record(cfg, "coupling_npz", list(reversed(ids)),
                                 source="test")


def _coupling_other_size(root, cfg, ids):
    n = len(ids) + 1
    upper = sp.triu(sp.random(n, n, density=0.2, format="csr", random_state=1), k=1)
    upper.data = np.rint(upper.data * 9 + 1)
    sp.save_npz(root / "Synthetic_coupling.npz", (upper + upper.T).tocsr().astype(np.int32))
    alignment.write_build_record(cfg, "coupling_npz", ids + ["P99999"], source="test")


@pytest.mark.parametrize("damage,problem", [
    (_coupling_unrecorded, "no build record"),
    (_coupling_other_order, "order differs"),
    (_coupling_other_size, "row count differs"),
])
def test_a_stale_coupling_matrix_omits_the_mode(tmp_path, damage, problem):
    build_corpus(tmp_path, 40, coupling=True)
    cfg = load_config(tmp_path / "corpus.toml")
    damage(tmp_path, cfg, [f"P{i:05d}" for i in range(40)])
    result = export(tmp_path)
    page = Page(tmp_path / "graph.html")
    assert "cp" not in page.pools
    assert problem in page.notes["cp"]
    assert page.notes["cp"] in result.stdout


def _write_clusters(root: Path, n: int, *, absent=(), blank=()) -> None:
    rows = [{paper_identity.ID_COLUMN: f"P{i:05d}",
             "cluster_embeddings": "" if i in blank else str(i % 4),
             "cluster_tfidf": str(i % 3)}
            for i in range(n) if i not in absent]
    order = np.random.default_rng(9).permutation(len(rows))
    _write_csv(root / "Synthetic_clusters.csv",
               [paper_identity.ID_COLUMN, "cluster_embeddings", "cluster_tfidf"],
               [rows[i] for i in order])


def test_cluster_colours_follow_paper_id_not_row(tmp_path):
    """Shuffled table, a paper absent, a blank cell: joined on paper_id."""
    n = 20
    build_corpus(tmp_path, n)
    _write_clusters(tmp_path, n, absent={5}, blank={7})
    export(tmp_path)
    data = _const(Path(tmp_path / "graph.html").read_text(encoding="utf-8"),
                  "CLUSTER_DATA")
    nodes = data["cluster_embeddings"]["nodes"]
    expected = {str(i): (-1 if i in (5, 7) else i % 4) for i in range(n)}
    assert nodes == expected
    # The pages' labels, from the registry.
    assert data["cluster_embeddings"]["label"] == "Embeddings (HDBSCAN)"
    assert data["cluster_tfidf"]["label"] == "TF-IDF (HDBSCAN)"


def test_a_disabled_spaces_stale_cluster_column_is_not_offered(tmp_path):
    n = 20
    build_corpus(tmp_path, n, config="[spaces.lexical]\nenabled = false\n")
    _write_clusters(tmp_path, n)
    export(tmp_path)
    data = _const(Path(tmp_path / "graph.html").read_text(encoding="utf-8"),
                  "CLUSTER_DATA")
    assert "cluster_tfidf" not in data
    assert "cluster_embeddings" in data


def test_a_topic_legend_comes_from_its_label_file(tmp_path):
    n = 12
    build_corpus(tmp_path, n)
    rows = [{paper_identity.ID_COLUMN: f"P{i:05d}",
             "cluster_topic_tfidf": str(i % 3 - 1)} for i in range(n)]
    _write_csv(tmp_path / "Synthetic_clusters.csv",
               [paper_identity.ID_COLUMN, "cluster_topic_tfidf"], rows)
    labels = {"-1": "Outliers", "0": "minds_machines", "1": "ethics_rights"}
    cfg = load_config(tmp_path / "corpus.toml")
    Path(cfg.artifact("topic_labels_lexical")).write_text(json.dumps(labels),
                                                          encoding="utf-8")
    export(tmp_path)
    data = _const(Path(tmp_path / "graph.html").read_text(encoding="utf-8"),
                  "CLUSTER_DATA")
    assert data["cluster_topic_tfidf"]["leg_labels"] == labels


def test_a_duplicated_cluster_paper_id_disables_cluster_colouring(tmp_path):
    n = 12
    build_corpus(tmp_path, n)
    rows = [{paper_identity.ID_COLUMN: f"P{i:05d}", "cluster_embeddings": str(i % 2)}
            for i in range(n)]
    rows[1][paper_identity.ID_COLUMN] = rows[0][paper_identity.ID_COLUMN]
    _write_csv(tmp_path / "Synthetic_clusters.csv",
               [paper_identity.ID_COLUMN, "cluster_embeddings"], rows)
    result = export(tmp_path)
    data = _const(Path(tmp_path / "graph.html").read_text(encoding="utf-8"),
                  "CLUSTER_DATA")
    assert data == {}
    assert "cluster colouring disabled" in result.stdout
