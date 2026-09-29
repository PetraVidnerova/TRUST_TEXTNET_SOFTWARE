"""
Generate a standalone HTML graph using pyvis (vis.js).
Embed in any webpage with:
    <iframe src="graph.html" width="100%" height="800px" frameborder="0"></iframe>

Every input path, the output filename, the per-paper-page directory and the
per-space thresholds come from the corpus configuration (see corpus_config.py).

Node ids are row numbers because that is how the embedding arrays and the
pre-computed edge lists are addressed. Everything else goes through the paper's
identifier: annotation sources are joined on it (records naming a paper or claim
this corpus does not hold are counted and reported), keyphrases and cluster
assignments are joined on it (a keyphrase table that is not exactly this
corpus omits the keyword mode; a paper absent from the clusters table is
noise), the coupling matrix — addressed by row like the arrays — must pass the
alignment guard or its mode is omitted, and the link to a paper's detail page
is built from it, matching export_paper_pages.py's papers/{id}.html.

Annotation is a plugin (annotation.py), off by default.  Off, the page carries
no annotation control, constant or script, and no annotation file is opened;
on, every loaded source — the NLI table and each configured JSONL file — is a
selectable colouring, and each paper's panel lists its stances per claim.

Only what is drawn is shipped, and above a size gate the graph is laid out
before it ships:

* the page draws its own first view from the compact pools, so no duplicate
  edge list and no duplicate tooltip is written into the file;
* every embedded pool is bounded by ``[viewer].max_embedded_edges``: a
  similarity space whose pool is larger is refused by name and the other
  spaces still export, and a keyword or coupling pool over the same budget is
  omitted with the reason stated;
* at or above ``[viewer].layout_min_nodes`` papers the node positions are
  computed here (graph_layout.py, UMAP in canonical paper_id order) and the
  page opens frozen instead of force-laying-out the corpus in the browser;
* above ``[viewer].quadratic_max_nodes`` the pairwise keyword pool and the
  unbounded coupling pool are omitted, with the reason printed and shown in
  the page;
* the page draws at most ``[viewer].max_display_edges`` edges — strongest
  first — and says "X of Y" when it has to choose.

Every representation space is optional.  The index is whichever space's is
the authority (paper_identity.index_path), each array goes through the
alignment guard (analysis_record.check_space), and a space that is disabled,
not built or diverged has its mode omitted with the guard's reason.  The
layout, and the similarity mode the page opens on, come from the first
available space of semantic, fine-tuned, lexical; with no space at all the
export is refused.

Every default leaves a small corpus exactly as it was: one self-contained file,
opened over file:// with no server, at any corpus size.

Usage:
    uv run python3 -m corpus_network.export_html
    uv run python3 -m corpus_network.export_html --threshold 0.75 --output my_graph.html
    uv run python3 -m corpus_network.export_html --config other_corpus.toml
"""
import argparse
import colorsys
import csv
import html as html_lib
import json
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
from pyvis.network import Network

from corpus_network import alignment
from corpus_network import analysis_record
from corpus_network import annotation
from corpus_network import corpus_config
from corpus_network import graph_construction
from corpus_network import graph_layout
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

KEYWORDS_FILE      = CFG.artifact("keywords")
CLUSTERS_FILE      = CFG.artifact("clusters")
COUPLING_FILE      = CFG.artifact("coupling_npz")
# Directory of per-paper pages, as linked from the graph (export_paper_pages.py
# writes them there — one configuration key, so the two cannot disagree).
PAPER_PAGES_DIR = CFG.artifact("paper_pages_dir")
GRAPH_HTML      = CFG.artifact("graph_html")

# The year-colour range: [viewer].year_min / year_max, or — for a bound left
# unset — the corpus's own, set in main() from the index's `year` column
# (corpus_config.year_range).
YEAR_MIN, YEAR_MAX = 0, 0
MIN_SHARED_KW   = int(CFG.get("viewer.min_shared_keywords", 2))  # default for keyword edges
MIN_SHARED_REFS = int(CFG.get("viewer.min_shared_refs", 3))      # default for coupling edges
SIM_PRECOMPUTE_MIN = float(CFG.get("spaces.semantic.viewer_min", 0.92))
# TF-IDF cosines are far smaller than SPECTER2's, so this mode has its own scale.
TFIDF_PRECOMPUTE_MIN = float(CFG.get("spaces.lexical.viewer_min", 0.08))
TFIDF_DEFAULT_THR    = float(CFG.get("spaces.lexical.viewer_default", 0.12))
SIM_STEPS   = list(CFG.get("spaces.semantic.viewer_steps", []))
TFIDF_STEPS = list(CFG.get("spaces.lexical.viewer_steps", []))
KW_STEPS    = list(CFG.get("viewer.keyword_steps", []))
CP_STEPS    = list(CFG.get("viewer.coupling_steps", []))

# Scale gates.  Validated at load by corpus_config, and every default sits
# above what a small corpus needs, so none of them fires for one.
LAYOUT_MIN_NODES    = int(CFG.get("viewer.layout_min_nodes", 2000))
MAX_DISPLAY_EDGES   = int(CFG.get("viewer.max_display_edges", 100000))
MAX_EMBEDDED_EDGES  = int(CFG.get("viewer.max_embedded_edges", 1000000))
QUADRATIC_MAX_NODES = int(CFG.get("viewer.quadratic_max_nodes", 2000))

# A ranked (kNN) pool has no meaningful threshold of its own, so its slider
# steps are quantiles of its own weights.  ``method="lower"`` makes every step
# a weight that is actually in the pool, so no step can draw an empty graph.
RANKED_QUANTILES = (0.0, 0.2, 0.4, 0.6, 0.75, 0.875, 0.95)
# Steps are floored, never rounded, to this many decimals: rounding one up past
# the weight it came from would be exactly how a step draws nothing.
RANKED_DECIMALS = 3


def year_to_color(year_str: str) -> str:
    try:
        y = int(year_str)
    except (ValueError, TypeError):
        return "#888888"
    t = max(0.0, min(1.0, (y - YEAR_MIN) / max(YEAR_MAX - YEAR_MIN, 1)))
    r = int(30  + t * 220)
    g = int(100 - t * 60)
    b = int(220 - t * 190)
    return f"#{r:02x}{g:02x}{b:02x}"


def slugify(text: str) -> str:
    text = text.lower().rstrip(".")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text[:60]


def load_annotations(paper_ids):
    """Every available annotation source, keyed by node, for the page.

    Called only with annotation on.  Returns ``None`` when no source yielded a
    stance, so the page then carries no annotation control either; otherwise
    ``{"claims", "sources", "labels", "nodes", "reasons"}`` where

      nodes:   {node_id: {claim_key: {source: stance}}}
      reasons: {node_id: {claim_key: {source: reason}}}

    The join is annotation.load_sources's, on the paper's identifier, resolved
    to a node through the index.  Reasons sit in their own map so the (much
    smaller) stance map stays cheap to scan in the node-colouring loop.
    """
    print("Loading annotation sources…")
    sources = annotation.load_sources(CFG, paper_ids)
    if not sources:
        print("  No annotation source yielded a stance — annotation controls "
              "omitted.")
        return None
    node_of = {pid: str(i) for i, pid in enumerate(paper_ids) if pid}
    nodes, reasons = {}, {}
    for src in sources:
        for paper_id, per_claim in src.data.items():
            nid = node_of[paper_id]
            for claim, (stance, reason) in per_claim.items():
                nodes.setdefault(nid, {}).setdefault(claim, {})[src.name] = stance
                if reason:
                    reasons.setdefault(nid, {}).setdefault(claim, {})[src.name] = reason
    print(f"  annotation: {len(nodes)} nodes, sources "
          f"{[src.name for src in sources]}")
    return {
        "claims": [{k: c[k] for k in ("key", "label", "pro", "con")}
                   for c in annotation.claims(CFG)],
        "sources": [src.name for src in sources],
        "labels": {src.name: src.label for src in sources},
        "nodes": nodes,
        "reasons": reasons,
    }


# ── The annotation plugin's share of the page ─────────────────────────────────
# Kept out of the page template entirely: main() splices these in only when the
# plugin is on and a source yielded stances, so a corpus with annotation off
# ships none of it.

ANN_CSS = """
      .pp-badge-click { cursor: pointer; }
      .pp-badge-click:hover { box-shadow: 0 0 0 2px rgba(150,150,255,0.55); }
      #paper-panel-body tr.pp-reason td {
        color: #9a9ac8; font-size: 0.74rem; line-height: 1.55; text-align: left;
        background: #10121e; padding: 7px 9px; width: auto;
      }
      .pp-reason-src {
        display: block; color: #6060b8; font-size: 0.66rem;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px;
      }
"""

ANN_PANEL = """
        <div class="pp-section-label">Classifications</div>
        <div style="color:#3c3c72;font-size:0.68rem;margin:-2px 0 5px">
          click a badge for the source's justification
        </div>
        <table id="paper-panel-clf">
          <thead>
            <tr>
              <th style="color:#404080;font-size:0.72rem;font-weight:normal;text-align:left;padding:2px 5px;border-bottom:1px solid #1a1c2a">Claim</th>
              @@HEADER_CELLS@@
            </tr>
          </thead>
          <tbody id="paper-panel-clf-body"></tbody>
        </table>
"""

ANN_OVERLAY = """
      <label style="margin-top:6px">Colour by classification</label>
      <select id="clf-source-select">
        <option value="">— none —</option>
        @@SOURCE_OPTIONS@@
      </select>
      <select id="clf-claim-select" style="display:none">
        <option value="">— select claim —</option>
      </select>

      <div id="clf-legend" style="display:none">
        <div><span class="leg-dot" style="background:#44dd88"></span><span id="clf-leg-pos">supports</span></div>
        <div><span class="leg-dot" style="background:#ff4455"></span><span id="clf-leg-neg">opposes</span></div>
        <div><span class="leg-dot" style="background:#333348"></span>neutral / not classified</div>
      </div>
"""

ANN_JS = """
      // ── Annotation (the optional plugin) ──
      const CLF_NODE_DATA     = @@NODES@@;   // node_id → {claim → {source → stance}}
      const CLF_REASONS       = @@REASONS@@;     // node_id → {claim → {source → reason}}
      const CLF_CLAIMS        = @@CLAIMS@@;       // [{key, label, pro, con}]
      const CLF_SOURCES       = @@SOURCES@@;       // source names, in order
      const CLF_SOURCE_LABELS = @@LABELS@@;
      const CLF_CLAIM_BY_KEY  = Object.fromEntries(CLF_CLAIMS.map(c => [c.key, c]));

      const STANCE_COLOR = {
        "supports": { background: "#44dd88", border: "#22bb66" },
        "opposes":  { background: "#ff4455", border: "#cc2233" },
        "neutral":  { background: "#333348", border: "#444460" },
      };

      const clfSourceSel = document.getElementById("clf-source-select");
      const clfClaimSel  = document.getElementById("clf-claim-select");
      CLF_CLAIMS.forEach(c => {
        const opt = document.createElement("option");
        opt.value = c.key;
        opt.textContent = c.label;
        opt.title = c.pro + " / " + c.con;
        clfClaimSel.appendChild(opt);
      });

      COLOR_OVERLAYS.push({
        active: () => !!(clfSourceSel.value && clfClaimSel.value),
        style: sid => {
          const stance = CLF_NODE_DATA[sid]?.[clfClaimSel.value]?.[clfSourceSel.value]
                         || "neutral";
          return { color: STANCE_COLOR[stance] || STANCE_COLOR["neutral"],
                   size: stance !== "neutral" ? 16 : 8 };
        },
      });

      clfSourceSel.addEventListener("change", function() {
        const source = this.value;
        clfClaimSel.style.display = source ? "" : "none";
        if (!source) {
          clfClaimSel.value = "";
          document.getElementById("clf-legend").style.display = "none";
        }
        applyColors();
      });

      clfClaimSel.addEventListener("change", function() {
        const show  = !!(clfSourceSel.value && this.value);
        document.getElementById("clf-legend").style.display = show ? "block" : "none";
        document.getElementById("cluster-legend").style.display =
          show ? "none" : (currentColorMode && CLUSTER_DATA[currentColorMode] ? "block" : "none");
        const claim = CLF_CLAIM_BY_KEY[this.value];
        if (show && claim) {
          document.getElementById("clf-leg-pos").textContent = claim.pro;
          document.getElementById("clf-leg-neg").textContent = claim.con;
        }
        applyColors();
      });

      function toggleReason(id) {
        const row = document.getElementById(id);
        if (row) row.hidden = !row.hidden;
      }

      // One row per claim, one column per source; a badge with a reason is
      // clickable and expands it underneath.
      PANEL_SECTIONS.push(function(nodeId) {
        let clfRows = "";
        const nodeReasons = CLF_REASONS[String(nodeId)] || {};
        CLF_CLAIMS.forEach((claim, ci) => {
          const nodeClf = CLF_NODE_DATA[String(nodeId)]?.[claim.key] || {};
          let reasonRows = "";
          const cells = CLF_SOURCES.map((src, si) => {
            const stance = nodeClf[src] || "—";
            const bg     = STANCE_COLOR[stance]?.background || "#222233";
            const reason = (nodeReasons[claim.key] || {})[src];
            if (!reason) {
              return `<td style="text-align:center"><span class="pp-badge" style="background:${bg}">${stance}</span></td>`;
            }
            const rid = `pp-reason-${ci}-${si}`;
            reasonRows += `<tr id="${rid}" class="pp-reason" hidden><td colspan="${CLF_SOURCES.length + 1}">`
              + `<span class="pp-reason-src">${escapeHtml(CLF_SOURCE_LABELS[src] || src)} · ${escapeHtml(claim.label)} ${stance}</span>`
              + `${escapeHtml(reason)}</td></tr>`;
            return `<td style="text-align:center"><span class="pp-badge pp-badge-click" `
              + `style="background:${bg}" onclick="toggleReason('${rid}')" `
              + `title="Click to show the justification">${stance}</span></td>`;
          }).join("");
          clfRows += `<tr title="${escapeHtml(claim.pro)} / ${escapeHtml(claim.con)}">
            <td style="font-size:0.75rem;color:#8080b0">${escapeHtml(claim.label)}</td>${cells}
          </tr>` + reasonRows;
        });
        document.getElementById("paper-panel-clf-body").innerHTML = clfRows;
      });
"""


def _js_json(value) -> str:
    """JSON for a <script> block: a "</script>" inside a reason cannot end it."""
    return json.dumps(value, ensure_ascii=False).replace("</", "<\\/")


def annotation_fragments(ann: dict) -> dict:
    """The plugin's CSS, panel section, overlay controls and script, filled in."""
    labels = ann["labels"]
    esc = html_lib.escape
    header_cells = "\n              ".join(
        '<th style="color:#404080;font-size:0.72rem;font-weight:normal;text-align:center;'
        f'padding:2px 5px;border-bottom:1px solid #1a1c2a">{esc(labels[s])}</th>'
        for s in ann["sources"])
    source_options = "\n        ".join(
        f'<option value="{esc(s)}">{esc(labels[s])}</option>' for s in ann["sources"])
    js = ANN_JS
    for token, value in (("@@NODES@@", ann["nodes"]), ("@@REASONS@@", ann["reasons"]),
                         ("@@CLAIMS@@", ann["claims"]), ("@@SOURCES@@", ann["sources"]),
                         ("@@LABELS@@", labels)):
        js = js.replace(token, _js_json(value))
    return {
        "css": ANN_CSS,
        "panel": ANN_PANEL.replace("@@HEADER_CELLS@@", header_cells),
        "overlay": ANN_OVERLAY.replace("@@SOURCE_OPTIONS@@", source_options),
        "js": js,
    }


def cluster_to_color(cid: int) -> str:
    """Map a cluster ID to a hex colour. Noise (-1) → gray."""
    if cid < 0:
        return "#555566"
    # Golden-angle hue stepping gives maximally distinct colours
    hue = (cid * 137.508) % 360
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.55, 0.70)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def load_cluster_data(table_ids):
    """Return ``{column: {label, nodes, palette, leg_labels}}``, or ``{}``.

    The columns offered, their labels and their topic-label files come from
    analysis_record.shown() — the registry the paper pages read too — so a
    column of a disabled space, or of the annotation plugin with it off, is not
    offered however stale the table is, and a column is called the same thing
    here as on its paper's page.

    Assignments are joined to nodes on ``paper_id``, never by row: a node whose
    paper is absent from the table, or whose cell is blank, is noise (-1).  A
    table whose papers cannot be identified colours nothing.
    """
    if not os.path.exists(CLUSTERS_FILE):
        print(f"  No {CLUSTERS_FILE} found — cluster colouring will be disabled.")
        return {}
    if not table_ids:
        print(f"  cluster colouring disabled: the index carries no verified "
              f"{paper_identity.ID_COLUMN} for every row, so {CLUSTERS_FILE} "
              "cannot be joined to its nodes — run migrate_identity.py")
        return {}
    df = pd.read_csv(CLUSTERS_FILE, dtype={paper_identity.ID_COLUMN: str})
    # A legacy table gains its identifiers here, by verification against a
    # table that has them.  Its order no longer matters — the join below is on
    # the identifier — so only a table that could not be identified at all
    # stops the colouring.
    df, how, problems = paper_identity.ensure_frame_identity(
        df, CFG, table=CLUSTERS_FILE)
    for problem in problems:
        print(f"  warning: {problem}")
    if how is None:
        print(f"  cluster colouring disabled: {CLUSTERS_FILE} has no usable "
              f"{paper_identity.ID_COLUMN}")
        return {}
    ids = [str(v if v == v else "").strip()
           for v in df[paper_identity.ID_COLUMN]]
    duplicated = sorted(pid for pid, n in Counter(ids).items() if pid and n > 1)
    if duplicated:
        print(f"  cluster colouring disabled: {CLUSTERS_FILE} holds "
              f"{paper_identity.ID_COLUMN} {', '.join(duplicated[:5])} on more "
              "than one row, so its clusters cannot be joined to nodes")
        return {}
    row_of = {pid: r for r, pid in enumerate(ids) if pid}
    rows = [row_of.get(pid) for pid in table_ids]
    absent = sum(r is None for r in rows)
    if absent:
        print(f"  {absent} of {len(table_ids)} papers are not in "
              f"{CLUSTERS_FILE} — shown as noise")
    blank = sum(1 for pid in ids if not pid)
    if blank:
        print(f"  {blank} row(s) of {CLUSTERS_FILE} have no "
              f"{paper_identity.ID_COLUMN} — ignored")
    wanted = set(table_ids)
    strangers = sum(1 for pid in ids if pid and pid not in wanted)
    if strangers:
        print(f"  {strangers} row(s) of {CLUSTERS_FILE} name a paper not in "
              "the index — ignored")

    result = {}
    for m in analysis_record.shown(CFG):
        if m.column not in df.columns:
            continue
        column = pd.to_numeric(df[m.column], errors="coerce").tolist()
        node_clusters = {}
        for i, r in enumerate(rows):
            value = column[r] if r is not None else float("nan")
            node_clusters[i] = int(value) if math.isfinite(value) else -1
        unique_ids    = sorted(set(c for c in node_clusters.values() if c >= 0))
        palette       = {cid: cluster_to_color(cid) for cid in unique_ids}
        palette[-1]   = cluster_to_color(-1)
        # A topic column's legend names its topics, from the label file
        # written beside it.
        topic_labels = {}
        if m.labels_key:
            labels_file = CFG.artifact(m.labels_key)
            if os.path.exists(labels_file):
                with open(labels_file, encoding="utf-8") as f:
                    topic_labels = json.load(f)
        if topic_labels:
            leg_labels = {str(cid): topic_labels.get(str(cid), f"Topic {cid}")
                          for cid in unique_ids}
            leg_labels["-1"] = topic_labels.get("-1", "Noise")
        else:
            leg_labels = {}
        result[m.column] = {"label": m.label, "nodes": node_clusters,
                            "palette": palette, "leg_labels": leg_labels}
        print(f"  {m.label}: {len(unique_ids)} clusters")
    return result


def build_similarity_edges(embeddings, sim_min, space):
    """Return ``(edges, refusal)`` — compact ``[from, to, sim]`` for `space`.

    How the edges are chosen is that space's business: `[spaces.<space>]`
    selects the threshold strategy (every pair at or above `sim_min`, which is
    the space's `viewer_min`) or the kNN strategy (each row's nearest
    neighbours, which is what bounds the edge count on a large corpus).
    graph_construction builds them a row block at a time, so no N x N matrix is
    allocated here however big the corpus is.  Edge visual properties are still
    computed client-side to keep the file small.

    A pool larger than ``[viewer].max_embedded_edges`` is *refused*, not
    truncated: a truncated similarity pool would silently be a different graph
    from the one the configuration asked for.  The accumulation stops at the
    limit — the threshold pass is a generator, so the rest is never built — and
    ``refusal`` says which knob to turn.  The other spaces still export.
    """
    how = graph_construction.describe(CFG, space, sim_min)
    strategy = graph_construction.strategy_for(CFG, space)
    print(f"Computing {space} similarity edges ({how})…")
    edges = []
    for i, j, w in graph_construction.iter_edges_for_space(
            CFG, space, embeddings, threshold=sim_min):
        edges.append([i, j, round(w, 4)])
        if len(edges) > MAX_EMBEDDED_EDGES:
            fix = (f'set [spaces.{space}].strategy = "knn", which bounds the '
                   "pool at knn_k edges per paper"
                   if strategy == graph_construction.STRATEGY_THRESHOLD else
                   f"lower [spaces.{space}].knn_k")
            refusal = (f"{space}: the pool passed "
                       f"[viewer].max_embedded_edges ({MAX_EMBEDDED_EDGES:,}) "
                       f"at {len(embeddings)} papers ({how}) — {fix}, or raise "
                       "[viewer].max_embedded_edges if the file can carry it")
            print(f"  refused — {refusal}")
            return [], refusal
    print(f"  {len(edges)} similarity edges pre-computed ({how})")
    return edges, None


# The order a space is chosen in for the layout and the default graph mode:
# the first enabled, built space whose array passes the alignment guard.  It
# differs from paper_identity.INDEX_AUTHORITIES (semantic, lexical,
# fine-tuned) on purpose: the layout wants the space that draws best, while
# the index authority wants the index most likely to exist.
LAYOUT_ORDER = ("semantic", "finetuned", "lexical")


def load_space(space: str, table_ids, table: str):
    """``(array, None)`` for a space the guard vouches for, or ``(None, reason)``.

    Every array goes through analysis_record.check_space — the one guard — so
    a disabled, unbuilt, diverged or unrecorded space is never drawn: its mode
    is omitted with the guard's own reason, and the other spaces still export.
    """
    check = analysis_record.check_space(CFG, space, table_ids, requested=False,
                                        table=table, skip_diverged=True)
    if isinstance(check, str):
        return None, check
    print(f"Loading {space} array {check.path}…")
    return analysis_record.load_checked(check, space).array.astype(np.float32), None


def omit(what: str, reason: str):
    """Say out loud why a mode is not in the file, and return an empty pool.

    Every path that drops a mode goes through here, so the page can never lose
    a button without the legend saying which one and why — a missing file is as
    much a reason as a gate.
    """
    print(f"  omitted — {reason}")
    return [], 0, reason


def keyword_sets(rows, fieldnames, table_ids):
    """``(sets, None)`` — each node's keyphrase set, in node order — or
    ``(None, problem)``.

    The keyphrase table is joined to the nodes on ``paper_id``, never by row,
    and only when it describes exactly the index's papers: a paper missing or
    extra, an identifier on two rows, or a table or index without identifiers
    would pair one paper's keyphrases with another paper's node.
    """
    col = paper_identity.ID_COLUMN
    if not table_ids:
        return None, (f"the index carries no verified {col} for every row, so "
                      f"{KEYWORDS_FILE} cannot be joined to its nodes — run "
                      "migrate_identity.py")
    if col not in (fieldnames or []):
        return None, f"{KEYWORDS_FILE} has no {col} column"
    ids = [str(row.get(col) or "").strip() for row in rows]
    blank = sum(1 for pid in ids if not pid)
    if blank:
        return None, f"{KEYWORDS_FILE} has {blank} row(s) with no {col}"
    duplicated = sorted(pid for pid, n in Counter(ids).items() if n > 1)
    if duplicated:
        return None, (f"{KEYWORDS_FILE} holds {col} "
                      f"{', '.join(duplicated[:5])} on more than one row")
    held, wanted = set(ids), set(table_ids)
    missing = [pid for pid in table_ids if pid not in held]
    extra = [pid for pid in ids if pid not in wanted]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"{len(missing)} paper(s) of the index are missing "
                         f"from it (first {missing[0]})")
        if extra:
            parts.append(f"{len(extra)} paper(s) in it are not in the index "
                         f"(first {extra[0]})")
        return None, f"{KEYWORDS_FILE} is not this corpus: " + "; ".join(parts)
    by_id = {pid: set(k.strip().lower()
                      for k in (row.get("keywords") or "").split(";") if k.strip())
             for pid, row in zip(ids, rows)}
    return [by_id[pid] for pid in table_ids], None


def build_keyword_edges(n_nodes, table_ids):
    """Return ``(edges, max_shared, omission)`` for keyword-overlap edges.

    Keyphrases are joined to nodes on ``paper_id`` (keyword_sets); a table
    that does not describe exactly the index's papers omits the mode, saying
    why and that extract_keywords.py rebuilds it.

    The pool is built by comparing every pair of papers' keyword sets — an
    O(N^2) loop this story is explicitly not allowed to fix, only to gate.  So
    above ``[viewer].quadratic_max_nodes`` the mode is omitted and ``omission``
    says why, rather than the export sitting in a loop for an hour; and the
    pool that loop produces is bounded by ``[viewer].max_embedded_edges`` like
    every other, since nothing about a corpus under the node gate bounds how
    many pairs share a keyword.
    """
    print("Computing keyword overlap edges…")
    # Existence first: a corpus with no keyword file is not a corpus that would
    # have needed 49,995,000 comparisons.
    if not os.path.exists(KEYWORDS_FILE):
        return omit("keywords", f"no keyphrases: {KEYWORDS_FILE} does not exist "
                                "(run extract_keywords.py)")
    if n_nodes > QUADRATIC_MAX_NODES:
        return omit("keywords",
                    f"keyword overlap is computed pair by pair — {n_nodes} "
                    f"papers is above [viewer].quadratic_max_nodes "
                    f"({QUADRATIC_MAX_NODES}), which would be "
                    f"{n_nodes * (n_nodes - 1) // 2:,} comparisons")
    with open(KEYWORDS_FILE, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames
    kw_sets, problem = keyword_sets(rows, fieldnames, table_ids)
    if problem:
        return omit("keywords", f"{problem} (run extract_keywords.py)")
    edges = []
    for i in range(len(kw_sets)):
        for j in range(i + 1, len(kw_sets)):
            w = len(kw_sets[i] & kw_sets[j])
            if w >= 1:
                edges.append([i, j, w])
        if len(edges) > MAX_EMBEDDED_EDGES:
            # Stop the loop rather than finish it: the pool is already too big
            # to embed, so the remaining rows would only make it bigger.
            return omit("keywords",
                        f"the keyword pool passed [viewer].max_embedded_edges "
                        f"({MAX_EMBEDDED_EDGES:,}) — raise it, or lower "
                        "[keyphrases].min_score so fewer keyphrases are shared")
    if not edges:
        return omit("keywords", "no two papers share a keyphrase")
    max_shared = max(e[2] for e in edges)
    print(f"  {len(edges)} keyword edges pre-computed (min shared=1), max shared={max_shared}")
    return edges, max_shared, None


def build_coupling_edges(n_nodes, table_ids):
    """Return ``(edges, max_coupling, omission)`` from the coupling matrix.

    Sparse, so cheap to load — but nothing bounds how many pairs share a
    reference, so it is gated on the same node count as the keyword pool and
    on the embed budget.  Its row and column indices become node ids, so the
    matrix must first pass the alignment guard against the index's
    identifiers: an unrecorded, resized or reordered matrix is omitted with
    the guard's own problems.
    """
    print("Loading bibliographic coupling edges…")
    if not os.path.exists(COUPLING_FILE):
        return omit("coupling", f"no coupling matrix: {COUPLING_FILE} does not "
                                "exist (run fetch_references.py, then "
                                "compute_coupling.py)")
    if n_nodes > QUADRATIC_MAX_NODES:
        return omit("coupling",
                    f"the coupling pool is bounded by nothing but the corpus's "
                    f"own citations — {n_nodes} papers is above "
                    f"[viewer].quadratic_max_nodes ({QUADRATIC_MAX_NODES})")
    if not table_ids:
        return omit("coupling", f"the index carries no verified "
                                f"{paper_identity.ID_COLUMN} for every row, so "
                                f"{COUPLING_FILE} cannot be proven to describe "
                                "its nodes — run migrate_identity.py")
    check = alignment.check_artifact(CFG, "coupling_npz",
                                     "[artifacts].coupling_npz", table_ids)
    if check.failed:
        return omit("coupling", f"{COUPLING_FILE} is not aligned with the "
                                "index: " + "; ".join(check.problems))
    import scipy.sparse as sp
    mat = sp.load_npz(COUPLING_FILE).tocoo()
    # Count the pairs, not half the stored entries: nnz // 2 is only the pair
    # count when the diagonal is empty, and a paper coupled with itself is
    # exactly what a coupling matrix's diagonal holds.
    pairs = int((mat.row < mat.col).sum())
    if pairs > MAX_EMBEDDED_EDGES:
        return omit("coupling",
                    f"the coupling pool holds {pairs:,} pairs, above "
                    f"[viewer].max_embedded_edges ({MAX_EMBEDDED_EDGES:,})")
    # Matrix is symmetric; keep the upper triangle only.
    edges = [[int(i), int(j), int(s)]
             for i, j, s in zip(mat.row, mat.col, mat.data) if i < j]
    if not edges:
        return omit("coupling", "no two papers share a reference")
    max_coupling = max(e[2] for e in edges)
    print(f"  {len(edges)} coupling edges (min shared refs=1), max shared={max_coupling}")
    return edges, max_coupling, None


# ── Pools: what the page is given to draw ────────────────────────────────────
#
# One dict per selectable mode, carrying its edges and everything the page
# needs to draw and filter them.  Keeping the slider steps, the normalisation
# floor and the default in the pool rather than in five parallel globals is
# what lets a ranked (kNN) pool and a thresholded one live side by side: the
# viewer asks the pool how to read its own weights instead of assuming they are
# cosines above a configured minimum.

def ranked_steps(weights):
    """Slider steps for a ranked pool: quantiles of its own weights.

    A kNN pool is *ranked*, not thresholded — it deliberately holds edges below
    any cut-off the configuration names, so offering it the space's
    ``viewer_steps`` would hide most of it at the first step and all of it at
    the last.  Its own quantiles always leave something to draw: every step is
    floored from a weight that is really in the pool, so ``weight >= step``
    matches at least the edge the step came from.
    """
    if not weights:
        return []
    arr = np.asarray(weights, dtype=np.float64)
    steps = []
    for q in RANKED_QUANTILES:
        value = float(np.quantile(arr, q, method="lower"))
        value = math.floor(value * 10 ** RANKED_DECIMALS) / 10 ** RANKED_DECIMALS
        if not steps or value > steps[-1]:
            steps.append(value)
    return steps


def similarity_pool(space, edges, *, label, color, sim_min, sim_top, steps,
                    default, title_prefix=None, title_decimals=None):
    """A pool of cosine-weighted edges, thresholded or ranked.

    Under the kNN strategy the space's configured ``viewer_min``,
    ``viewer_steps`` and ``viewer_default`` describe a graph that was never
    built, so they are replaced by the pool's own minimum, quantiles and
    lowest step.  Normalising against the pool's own minimum is also what keeps
    an edge length from going negative, which is what the threshold viewer did
    to a kNN pool.
    """
    ranked = graph_construction.strategy_for(CFG, space) == graph_construction.STRATEGY_KNN
    weights = [e[2] for e in edges]
    if ranked:
        sim_min = min(weights) if weights else 0.0
        sim_top = max(weights) if weights else 1.0
        steps = ranked_steps(weights)
        # Open at a middle step, not at the lowest: the lowest is the whole
        # pool by construction (its first quantile is the pool's own minimum),
        # and opening a ranked space on every edge it holds while a thresholded
        # one opens on a selective cut is not the same page.  The whole pool is
        # still one click away.
        default = steps[len(steps) // 2] if steps else sim_min
        label = f"{label} (kNN pool, k={graph_construction.knn_k_for(CFG, space)})"
        decimals = RANKED_DECIMALS
    else:
        decimals = 2
    return {
        "label": label,
        "kind": "similarity",
        "ranked": ranked,
        "edges": edges,
        "steps": [float(s) for s in steps],
        "default": float(default),
        "min": float(sim_min),
        # Never zero: the page divides by it.
        "range": float(max(sim_top - sim_min, 1e-6)),
        "max": float(sim_top),
        "decimals": decimals,
        "color": color,
        "titlePrefix": title_prefix,
        "titleDecimals": title_decimals,
    }


def count_pool(edges, *, label, color, steps, default, max_value, title_prefix):
    """A pool whose weight is a count — shared keywords, shared references."""
    return {
        "label": label,
        "kind": "count",
        "ranked": False,
        "edges": edges,
        "steps": [float(s) for s in steps],
        "default": float(default),
        "min": 0.0,
        "range": 1.0,
        "max": float(max_value or 1),
        "decimals": 0,
        "color": color,
        "titlePrefix": title_prefix,
        "titleDecimals": None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    default_threshold = float(CFG.get("spaces.semantic.viewer_default", 0.93))
    parser.add_argument("--threshold", type=float, default=default_threshold,
                        help="Minimum cosine similarity the similarity mode "
                             f"opens at (default: {default_threshold}). A space "
                             "on strategy = \"knn\" ignores it: a ranked pool "
                             "has no threshold, so it opens at a middle step of "
                             "its own weight quantiles")
    parser.add_argument("--output", default=GRAPH_HTML,
                        help=f"Output HTML file (default: {GRAPH_HTML})")
    parser.add_argument("--refresh-layout", action="store_true",
                        help="recompute the node layout instead of reusing the "
                             "cache. The cache is keyed by paper_id alone, so "
                             "changed [viewer].layout_* knobs and re-embedded "
                             "vectors do not invalidate it on their own")
    args = parser.parse_args()

    # Relative href from the graph page to a paper page, e.g. "papers/".
    paper_pages_href = (os.path.relpath(PAPER_PAGES_DIR,
                                        os.path.dirname(os.path.abspath(args.output)))
                        .replace(os.sep, "/") + "/")

    print("Loading data…")
    # The index maps node id (array row) to paper — whichever space's index is
    # the authority (paper_identity.index_path), so a corpus without the
    # semantic space still has one.
    index_file = paper_identity.index_path(CFG)
    if index_file is None:
        corpus_config.fail(paper_identity.no_index_message(CFG))
    index = pd.read_csv(
        index_file, dtype={paper_identity.ID_COLUMN: str}).fillna("")

    # Node id → paper identifier. The index is the authority for this mapping:
    # node ids address the embedding rows, the identifier says which paper each
    # one is, and every join and link below goes through the identifier.
    index, id_how, id_problems = paper_identity.ensure_frame_identity(
        index, CFG, table=index_file)
    for problem in id_problems:
        print(f"  warning: {problem}")
    if id_how not in (None, "present"):
        print(f"  attached {paper_identity.ID_COLUMN} from {id_how}")
    # Identifiers and page filenames come from one shared helper reading one
    # authority — the index — so these links and the files export_paper_pages.py
    # writes cannot be derived from two tables that disagree.
    paper_ids, paper_pages, page_problem = paper_identity.paper_pages(CFG)
    if page_problem:
        print(f"  warning: {page_problem} — per-paper links fall back to "
              "positional filenames")
    if len(paper_pages) != len(index):
        print(f"  warning: {index_file} named {len(paper_pages)} papers but "
              f"{len(index)} nodes were loaded — per-paper links fall back to "
              "positional filenames")
        paper_ids = [""] * len(index)
        paper_pages = [f"{i}.html" for i in range(len(index))]
    global YEAR_MIN, YEAR_MAX
    YEAR_MIN, YEAR_MAX = corpus_config.year_range(
        CFG, index["year"] if "year" in index.columns else [])
    print(f"  year colours: {YEAR_MIN}–{YEAR_MAX}")
    # What each space's array is proven against: the index's identifiers.
    table_ids = ([] if id_problems or paper_identity.ID_COLUMN not in index.columns
                 else [str(v).strip() for v in index[paper_identity.ID_COLUMN]])

    # Annotation is asked about before anything of it is touched: off, no
    # source is opened and the page below carries none of it.
    annotation_on = annotation.enabled(CFG)
    ann = load_annotations(paper_ids) if annotation_on else None
    cluster_data = load_cluster_data(table_ids)

    n_nodes = len(index)
    # Why a mode is not on the toolbar.  Collected as the pools are built and
    # both printed and shown in the page: an omitted mode with no reason given
    # is indistinguishable from a broken export.
    omissions: dict[str, str] = {}
    # Why each space is unavailable (disabled, unbuilt, diverged), by space.
    unavailable: dict[str, str] = {}
    # The layout and the default mode come from the first available space in
    # LAYOUT_ORDER; its array is kept for the layout.
    layout_space, layout_array = None, None

    embeddings, unavailable["semantic"] = load_space("semantic", table_ids,
                                                     index_file)
    sim_edges = []
    if embeddings is not None:
        layout_space, layout_array = "semantic", embeddings
        sim_edges, refusal = build_similarity_edges(embeddings,
                                                    SIM_PRECOMPUTE_MIN, "semantic")
        if refusal:
            omissions["sim"] = refusal
        elif not sim_edges:
            omissions["sim"] = (f"no pair of papers reaches "
                                f"[spaces.semantic].viewer_min ({SIM_PRECOMPUTE_MIN})")
    else:
        omit("semantic", unavailable["semantic"])
    kw_edges, max_shared, kw_omission = build_keyword_edges(n_nodes, table_ids)
    if kw_omission:
        omissions["kw"] = kw_omission
    cp_edges, max_coupling, cp_omission = build_coupling_edges(n_nodes, table_ids)
    if cp_omission:
        omissions["cp"] = cp_omission

    sim_edges_ft = []
    embeddings_ft, unavailable["finetuned"] = load_space("finetuned", table_ids,
                                                         index_file)
    if embeddings_ft is not None:
        sim_edges_ft, refusal = build_similarity_edges(
            embeddings_ft, SIM_PRECOMPUTE_MIN, "finetuned")
        if refusal:
            omissions["sim_ft"] = refusal
        elif not sim_edges_ft:
            omissions["sim_ft"] = (f"no pair of papers reaches "
                                   f"[spaces.semantic].viewer_min ({SIM_PRECOMPUTE_MIN})")
        if layout_space is None:
            layout_space, layout_array = "finetuned", embeddings_ft
        del embeddings_ft
    else:
        omit("finetuned", unavailable["finetuned"])
        omissions["sim_ft"] = unavailable["finetuned"]

    tfidf_edges = []
    embeddings_tfidf, unavailable["lexical"] = load_space("lexical", table_ids,
                                                          index_file)
    if embeddings_tfidf is not None:
        tfidf_edges, refusal = build_similarity_edges(
            embeddings_tfidf, TFIDF_PRECOMPUTE_MIN, "lexical")
        if refusal:
            omissions["tfidf"] = refusal
        elif not tfidf_edges:
            omissions["tfidf"] = (
                f"no pair of papers reaches [spaces.lexical].viewer_min "
                f"({TFIDF_PRECOMPUTE_MIN})")
        if layout_space is None:
            layout_space, layout_array = "lexical", embeddings_tfidf
        del embeddings_tfidf
    else:
        omit("lexical", unavailable["lexical"])
        omissions["tfidf"] = unavailable["lexical"]

    unavailable = {space: why for space, why in unavailable.items() if why}
    if layout_space is None:
        corpus_config.fail(
            "no representation space can be drawn — "
            + "; ".join(f"{space}: {why}" for space, why in unavailable.items())
            + f" — build one with {paper_identity.INDEX_BUILD_STEPS}")
    print(f"Layout space: {layout_space} (the first available of "
          f"{', '.join(LAYOUT_ORDER)})")

    # ── Layout ───────────────────────────────────────────────────────────────
    # Below the gate nothing changes: no coordinates are shipped and vis.js
    # lays the graph out in the browser exactly as it always has.  At or above
    # it the browser would be asked to force-lay-out a corpus it cannot, so the
    # positions are computed here and the page opens frozen.
    coords = None
    if n_nodes >= LAYOUT_MIN_NODES:
        print(f"Laying the graph out before it ships ({n_nodes} papers is at or "
              f"above [viewer].layout_min_nodes = {LAYOUT_MIN_NODES})…")
        coords, how = graph_layout.coordinates(CFG, layout_space, layout_array,
                                               paper_ids,
                                               refresh=args.refresh_layout)
        # One layout for the page, from the first available space (semantic,
        # then fine-tuned, then lexical): node positions are per node, not per
        # mode, so every other mode draws its own edges over those positions.
        # Said here rather than left for a reader to infer.
        print(f"  positions from {how} — the {layout_space} space's layout, "
              "which every mode's edges are drawn over")
        if len(coords) != n_nodes:
            # The array and the index describe different corpora — say so and
            # ship no coordinates rather than put nodes at other papers' places.
            print(f"  warning: the layout has {len(coords)} positions for "
                  f"{n_nodes} nodes — shipping none; run verify_alignment.py")
            coords = None
    else:
        print(f"Layout left to the browser ({n_nodes} papers is below "
              f"[viewer].layout_min_nodes = {LAYOUT_MIN_NODES}).")
    del layout_array

    print("Building graph…")
    net = Network(
        height="98vh", width="100%",
        bgcolor="#0e1117", font_color="white",
        notebook=False, cdn_resources="in_line",
    )
    physics = {
        "solver": "forceAtlas2Based",
        "forceAtlas2Based": {
            "springLength": 100,
            "springConstant": 0.08,
            "gravitationalConstant": -120,
            "centralGravity": 0.01,
            "damping": 0.9,
        },
        "stabilization": {"iterations": 500, "fit": True},
    }
    if coords is not None:
        # Physics off at load — the positions are already the answer it would
        # have spent minutes converging on.  "▶ Resume" still starts it.
        physics = {"enabled": False, **physics}
    net.set_options(json.dumps({
        "nodes": {"font": {"size": 9, "color": "white"}},
        "edges": {"smooth": False},
        "interaction": {
            "hover": True,
            "tooltipDelay": 100,
            "zoomView": True,
            "zoomSpeed": 0.5,
            "navigationButtons": True,
        },
        "physics": physics,
    }, indent=2))

    # No tooltip here: it would repeat, per node and in HTML, everything
    # NODE_META already carries.  The page builds the same tooltip from
    # NODE_META once, at load.
    for i, row in index.iterrows():
        node = {
            "label": str(row.get("year", "")),
            "size": 12,
            "color": year_to_color(row.get("year", "")),
        }
        if coords is not None:
            node["x"] = round(float(coords[i][0]), 1)
            node["y"] = round(float(coords[i][1]), 1)
        net.add_node(i, **node)

    # No edges here either: the page draws its own first view from the compact
    # pools below.  pyvis's DataSet was a second copy of an edge list nothing
    # ever read — 9.1 MB of the reference corpus's 16.7 MB file.

    print(f"Graph: {n_nodes} nodes, {len(sim_edges)} sim edges, "
          f"{len(kw_edges)} keyword edges, {len(cp_edges)} coupling edges")

    html = net.generate_html()

    # Expose vis.js DataSets and network as globals.  The page reaches vis.js
    # through nothing else, and it now draws every edge itself — so a
    # substitution that silently missed (pyvis's template having moved on)
    # would produce a file that exports cleanly and draws an empty graph
    # forever.  Each one is proved to have matched before it is applied.
    for needle, replacement in [
            ("nodes = new vis.DataSet(",
             "nodes = window.visNodes = new vis.DataSet("),
            ("edges = new vis.DataSet(",
             "edges = window.visEdges = new vis.DataSet("),
            ("network = new vis.Network(",
             "network = window.visNetwork = new vis.Network(")]:
        if needle not in html:
            corpus_config.fail(
                f"pyvis's generated page no longer contains {needle!r}, so the "
                "viewer cannot reach vis.js and would draw nothing at all. "
                f"Refusing to write {args.output}.")
        html = html.replace(needle, replacement)

    # Build per-node metadata for the side panel
    node_meta = {
        i: {
            "title":   str(row.get("title",   "") or ""),
            "authors": str(row.get("authors", "") or ""),
            "year":    str(row.get("year",    "") or ""),
            "doi":     str(row.get("doi",     "") or ""),
        }
        for i, row in index.iterrows()
    }
    node_meta_js = json.dumps(node_meta, ensure_ascii=False)

    # Build original colours lookup from index
    orig_colors = {i: year_to_color(str(row.get("year", "")))
                   for i, row in index.iterrows()}
    orig_colors_js = json.dumps(orig_colors)

    # The annotation plugin's markup, style and script — all empty when it is
    # off, so the page then carries no trace of it.
    ann_parts = annotation_fragments(ann) if ann else {
        "css": "", "panel": "", "overlay": "", "js": ""}

    # Cluster data for JS: {method_key: {nodes: {id: cid}, palette: {cid: color}, label: str}}
    cluster_js = json.dumps({
        key: {
            "label":      val["label"],
            "nodes":      {str(k): v for k, v in val["nodes"].items()},
            "palette":    {str(k): v for k, v in val["palette"].items()},
            "leg_labels": val.get("leg_labels", {}),
        }
        for key, val in cluster_data.items()
    })

    # ── The pools the page draws from ────────────────────────────────────────
    # One entry per selectable mode.  Each carries its edges and how to read
    # them, so a ranked kNN pool and a thresholded one can sit side by side.
    pools = {}
    if "semantic" not in unavailable and "sim" not in omissions:
        pools["sim"] = similarity_pool(
            "semantic", sim_edges, label="Similarity threshold",
            color="rgba(180,180,255,0.25)", sim_min=SIM_PRECOMPUTE_MIN,
            sim_top=1.0, steps=SIM_STEPS, default=args.threshold)
    elif "semantic" in unavailable and sim_edges_ft:
        # The semantic space is not there to draw, so the similarity mode —
        # and with it the default mode — draws the fine-tuned space, the next
        # in LAYOUT_ORDER.  The page's own script is untouched: it opens on
        # "sim" whenever there is one, and the fine-tuned pool is that.
        pools["sim"] = similarity_pool(
            "finetuned", sim_edges_ft, label="Similarity threshold (fine-tuned)",
            color="rgba(180,180,255,0.25)", sim_min=SIM_PRECOMPUTE_MIN,
            sim_top=1.0, steps=SIM_STEPS, default=args.threshold)
        omissions["semantic"] = (f"{unavailable['semantic']} — the Similarity "
                                 "mode draws the fine-tuned space instead")
        sim_edges_ft = []
    elif "semantic" in unavailable:
        omissions["sim"] = unavailable["semantic"]
    if sim_edges_ft and "sim" in pools:
        # The fine-tuned pool is reached through the similarity mode's
        # Original/Fine-tuned toggle, so it only exists where that mode does.
        pools["sim_ft"] = similarity_pool(
            "finetuned", sim_edges_ft, label="Similarity threshold",
            color="rgba(180,180,255,0.25)", sim_min=SIM_PRECOMPUTE_MIN,
            sim_top=1.0, steps=SIM_STEPS, default=args.threshold)
    elif sim_edges_ft:
        omissions.setdefault("sim_ft", "it is a variant of the similarity mode, "
                                       "which is itself not shown")
    if tfidf_edges:
        pools["tfidf"] = similarity_pool(
            "lexical", tfidf_edges, label="TF-IDF cosine threshold",
            color="rgba(120,220,220,0.25)", sim_min=TFIDF_PRECOMPUTE_MIN,
            # Lexical cosines above ~0.6 are "very close"; normalising against
            # 1.0 would make every lexical edge the same length.
            sim_top=0.6, steps=TFIDF_STEPS, default=TFIDF_DEFAULT_THR,
            title_prefix="TF-IDF cosine: ", title_decimals=3)
    if kw_edges:
        pools["kw"] = count_pool(
            kw_edges, label="Min shared keywords", color="rgba(180,255,180,0.25)",
            steps=KW_STEPS, default=MIN_SHARED_KW, max_value=max_shared,
            title_prefix="shared keywords: ")
    if cp_edges:
        pools["cp"] = count_pool(
            cp_edges, label="Min shared references", color="rgba(255,200,150,0.25)",
            steps=CP_STEPS, default=MIN_SHARED_REFS, max_value=max_coupling,
            title_prefix="shared references: ")

    pools_js         = json.dumps(pools)
    omissions_js     = json.dumps(omissions, ensure_ascii=False)
    paper_pages_js   = json.dumps(paper_pages)
    max_display_js   = json.dumps(MAX_DISPLAY_EDGES)
    layout_frozen_js = json.dumps(coords is not None)

    injection = f"""
    <style>
      /* Graph mode toggle */
      #mode-toggle {{
        position: fixed;
        top: 12px; right: 12px;
        z-index: 999;
        display: flex;
        background: rgba(13,15,23,0.92);
        border: 1px solid #2a2a3a;
        border-radius: 8px;
        overflow: hidden;
        font-family: "Segoe UI", system-ui, sans-serif;
        font-size: 0.82rem;
        backdrop-filter: blur(4px);
      }}
      .mode-btn {{
        padding: 7px 16px;
        cursor: pointer;
        border: none;
        background: transparent;
        color: #7070a0;
        transition: background 0.15s, color 0.15s;
      }}
      .mode-btn.active {{
        background: rgba(120,120,200,0.35);
        color: #ffffff;
      }}
      .mode-btn:hover:not(.active) {{ background: rgba(80,80,120,0.3); color: #c0c0e0; }}

      /* Navigation button styling */
      div.vis-navigation div.vis-button {{
        opacity: 0.5;
        filter: grayscale(1) brightness(1.8);
      }}
      div.vis-navigation div.vis-button:hover {{
        opacity: 1.0;
        filter: grayscale(1) brightness(2.2);
        box-shadow: 0 0 6px 2px rgba(255,255,255,0.4) !important;
      }}
      div.vis-navigation div.vis-button:active {{
        filter: grayscale(1) brightness(2.5);
        box-shadow: 0 0 3px 3px rgba(255,255,255,0.7) !important;
      }}

      /* Left overlay */
      #left-overlay {{
        position: fixed;
        top: 12px; left: 12px;
        z-index: 999;
        background: rgba(13,15,23,0.92);
        border: 1px solid #2a2a3a;
        border-radius: 8px;
        padding: 10px 14px;
        font-family: "Segoe UI", system-ui, sans-serif;
        font-size: 0.82rem;
        color: #c0c0d0;
        min-width: 260px;
        max-width: 340px;
        backdrop-filter: blur(4px);
      }}
      #left-overlay label {{
        display: block;
        margin-bottom: 6px;
        font-size: 0.75rem;
        color: #7070a0;
        text-transform: uppercase;
        letter-spacing: 0.06em;
      }}
      #left-overlay select {{
        width: 100%;
        background: #1a1c2a;
        border: 1px solid #3a3a5a;
        color: #d0d0e8;
        border-radius: 5px;
        padding: 5px 8px;
        font-size: 0.82rem;
        cursor: pointer;
        outline: none;
        margin-bottom: 6px;
      }}
      #left-overlay select:focus {{ border-color: #6060aa; }}
      #cluster-legend {{
        display: none;
        margin-top: 8px;
        font-size: 0.78rem;
        line-height: 1.8;
      }}
      #cluster-legend {{
        max-height: 220px;
        overflow-y: auto;
      }}

      /* Threshold buttons */
      #threshold-section {{
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #2a2a3a;
      }}
      #threshold-section label {{
        margin-bottom: 6px;
      }}
      .thr-buttons {{
        display: flex;
        flex-wrap: wrap;
        gap: 4px;
      }}
      .thr-btn {{
        padding: 3px 8px;
        font-size: 0.75rem;
        cursor: pointer;
        border: 1px solid #3a3a5a;
        border-radius: 4px;
        background: #1a1c2a;
        color: #7070a0;
        transition: background 0.12s, color 0.12s;
      }}
      .thr-btn.active {{
        background: rgba(120,120,200,0.35);
        border-color: #6060aa;
        color: #ffffff;
      }}
      .thr-btn:hover:not(.active) {{ background: rgba(80,80,120,0.3); color: #c0c0e0; }}
      .edge-count {{
        font-size: 0.72rem;
        color: #6060a0;
        margin-top: 4px;
      }}
      /* "Edges drawn": trade detail for responsiveness without re-exporting. */
      #edge-budget-row {{
        display: flex;
        align-items: center;
        gap: 6px;
        margin-top: 6px;
        font-size: 0.72rem;
        color: #6060a0;
      }}
      #edge-budget-row select {{
        width: auto;
        margin-bottom: 0;
        padding: 2px 6px;
        font-size: 0.72rem;
      }}
      /* Why a mode is not on the toolbar.  Never silence, always a reason. */
      #mode-notes {{
        display: none;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid #2a2a3a;
        font-size: 0.72rem;
        line-height: 1.5;
        color: #6a6a9a;
      }}
      #mode-notes .mode-note {{ margin-bottom: 5px; }}
      #mode-notes .mode-note b {{ color: #8a8ac0; font-weight: 600; }}
      .leg-dot {{
        display: inline-block;
        width: 10px; height: 10px;
        border-radius: 50%;
        margin-right: 5px;
        vertical-align: middle;
      }}

      /* Paper detail panel */
      #paper-panel {{
        position: fixed;
        top: 0; right: -400px;
        width: 370px; height: 100vh;
        background: rgba(11,13,20,0.97);
        border-left: 1px solid #2a2a3a;
        z-index: 1100;
        overflow-y: auto;
        transition: right 0.22s ease;
        font-family: "Segoe UI", system-ui, sans-serif;
        backdrop-filter: blur(8px);
      }}
      #paper-panel.open {{ right: 0; }}
      #paper-panel-head {{
        display: flex; align-items: flex-start; gap: 8px;
        padding: 14px 14px 10px;
        border-bottom: 1px solid #1e2030;
        position: sticky; top: 0;
        background: rgba(11,13,20,0.98);
      }}
      #paper-panel-head h3 {{
        flex: 1; font-size: 0.88rem; font-weight: 600;
        color: #d8d8f0; line-height: 1.45; margin: 0;
      }}
      #paper-panel-close {{
        background: none; border: none; color: #5050a0;
        font-size: 1.1rem; cursor: pointer; padding: 0 2px;
        line-height: 1; flex-shrink: 0;
      }}
      #paper-panel-close:hover {{ color: #c0c0e0; }}
      #paper-panel-body {{ padding: 12px 14px; }}
      .pp-meta {{
        color: #6060a0; font-size: 0.8rem; line-height: 1.7; margin-bottom: 10px;
      }}
      .pp-meta a {{ color: #5577cc; text-decoration: none; }}
      .pp-meta a:hover {{ text-decoration: underline; }}
      .pp-section-label {{
        font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
        color: #404080; margin: 12px 0 6px;
        border-top: 1px solid #1a1c2a; padding-top: 10px;
      }}
      #paper-panel-body table {{ width: 100%; border-collapse: collapse; font-size: 0.78rem; }}
      #paper-panel-body td {{
        padding: 4px 5px; border-bottom: 1px solid #14162a; vertical-align: middle;
      }}
      #paper-panel-body td:first-child {{ color: #5050a0; width: 50%; }}
      .pp-badge {{
        display: inline-block; padding: 1px 8px; border-radius: 10px;
        font-size: 0.72rem; color: #fff;
      }}
{ann_parts["css"]}      #paper-panel-link {{
        display: block; margin: 16px 0 4px;
        padding: 7px 14px; border-radius: 6px; text-align: center;
        background: rgba(70,70,150,0.3); border: 1px solid #35356a;
        color: #9090d0; text-decoration: none; font-size: 0.82rem;
      }}
      #paper-panel-link:hover {{ background: rgba(90,90,180,0.4); color: #d0d0ff; }}
    </style>

    <div id="mode-toggle">
      <button class="mode-btn active" id="btn-sim" onclick="switchMode('sim')">Similarity</button>
      <button class="mode-btn"        id="btn-kw"  onclick="switchMode('kw')">Keywords</button>
      <button class="mode-btn"        id="btn-cp"  onclick="switchMode('cp')" style="display:none">Coupling</button>
      <button class="mode-btn"        id="btn-tfidf" onclick="switchMode('tfidf')" style="display:none">TF-IDF</button>
      <span id="emb-sep" style="width:1px;background:#2a2a3a;margin:6px 0;display:none"></span>
      <button class="mode-btn active" id="btn-emb-orig" onclick="switchEmb('orig')" style="display:none">Original</button>
      <button class="mode-btn"        id="btn-emb-ft"   onclick="switchEmb('ft')"   style="display:none">Fine-tuned</button>
      <span style="width:1px;background:#2a2a3a;margin:6px 0"></span>
      <button class="mode-btn" id="btn-physics" onclick="togglePhysics()">⏸ Freeze</button>
    </div>

    <div id="paper-panel">
      <div id="paper-panel-head">
        <h3 id="paper-panel-title"></h3>
        <button id="paper-panel-close" onclick="hidePaperPanel()">✕</button>
      </div>
      <div id="paper-panel-body">
        <div class="pp-meta" id="paper-panel-meta"></div>
{ann_parts["panel"]}        <div class="pp-section-label">Cluster assignments</div>
        <table id="paper-panel-clusters"></table>
        <a id="paper-panel-link" href="#" target="_blank">Open full paper page →</a>
      </div>
    </div>

    <div id="left-overlay">
      <label>Colour nodes by</label>
      <select id="color-select">
        <option value="">— year (default) —</option>
      </select>
{ann_parts["overlay"]}
      <div id="cluster-legend"></div>

      <div id="threshold-section">
        <label id="threshold-label">Similarity threshold</label>
        <div class="thr-buttons" id="thr-buttons"></div>
        <div class="edge-count" id="edge-count"></div>
        <div id="edge-budget-row">
          <span>edges drawn</span>
          <select id="edge-budget-select"></select>
        </div>
      </div>

      <div id="mode-notes"></div>
    </div>

    <script>
      const NODE_META         = {node_meta_js};
      const ORIG_COLORS       = {orig_colors_js};
      const CLUSTER_DATA      = {cluster_js};  // method_key → {{label, nodes, palette}}
      // node id → the paper page written for that paper's identifier
      const PAPER_PAGES       = {paper_pages_js};

      // Optional layers register here: a colour overlay is
      // {{active() → bool, style(nodeId) → {{color, size}}}} and wins over the
      // colour-by selector while active; a panel section is called with the
      // node id each time a paper's panel opens.
      const COLOR_OVERLAYS = [];
      const PANEL_SECTIONS = [];
      function overlayActive() {{ return COLOR_OVERLAYS.some(o => o.active()); }}

      // Populate colour-by dropdown with cluster options
      const colorSel = document.getElementById("color-select");
      Object.entries(CLUSTER_DATA).forEach(([key, val]) => {{
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = val.label;
        colorSel.appendChild(opt);
      }});

      // ── Colour-by selector ──
      let currentColorMode = "";   // "" = year, "__cluster__" = cluster

      document.getElementById("color-select").addEventListener("change", function() {{
        currentColorMode = this.value;
        const isCluster = currentColorMode && CLUSTER_DATA[currentColorMode];
        document.getElementById("cluster-legend").style.display =
          (isCluster && !overlayActive()) ? "block" : "none";
        if (isCluster) buildClusterLegend(currentColorMode);
        applyColors();
      }});

      function buildClusterLegend(methodKey) {{
        const el = document.getElementById("cluster-legend");
        el.innerHTML = "";
        if (!methodKey || !CLUSTER_DATA[methodKey]) return;
        const {{ palette, leg_labels }} = CLUSTER_DATA[methodKey];
        const ids = Object.keys(palette).map(Number).sort((a,b) => a - b);
        ids.forEach(cid => {{
          const color = palette[String(cid)];
          const sid   = String(cid);
          const label = leg_labels[sid]
            ? (cid < 0 ? leg_labels[sid] : `T${{cid}}: ${{leg_labels[sid]}}`)
            : (cid < 0 ? "Noise (unclustered)" : "Cluster " + cid);
          el.innerHTML +=
            `<div><span class="leg-dot" style="background:${{color}}"></span>${{label}}</div>`;
        }});
      }}

      function applyColors() {{
        if (!window.visNodes) return;
        const overlay = COLOR_OVERLAYS.find(o => o.active());
        const updates = [];
        window.visNodes.forEach(n => {{
          const sid = String(n.id);
          if (overlay) {{
            updates.push({{ id: n.id, ...overlay.style(sid) }});
          }} else if (currentColorMode && CLUSTER_DATA[currentColorMode]) {{
            const cd    = CLUSTER_DATA[currentColorMode];
            const cid   = String(cd.nodes[sid] ?? -1);
            const color = cd.palette[cid] || "#555566";
            updates.push({{ id: n.id, color, size: 12 }});
          }} else {{
            updates.push({{ id: n.id, color: ORIG_COLORS[sid] || "#888888", size: 12 }});
          }}
        }});
        window.visNodes.update(updates);
      }}
{ann_parts["js"]}
      // ── Graph mode switch + threshold buttons ──
      // One pool per selectable mode.  A pool carries its compact edge rows
      // ([from, to, weight]) and everything needed to read them: its slider
      // steps, the value the slider starts at, the floor and span its weights
      // normalise against, and whether it is thresholded or ranked.  Asking
      // the pool rather than assuming is what lets a kNN pool — which holds
      // edges below any configured cut, and whose weights would normalise
      // negative against one — be displayed at all.
      const POOLS             = {pools_js};
      // mode → why it is not on the toolbar.  Never silence, always a reason.
      const MODE_NOTES        = {omissions_js};
      const MAX_DISPLAY_EDGES = {max_display_js};
      // True when the positions shipped with the page: physics would only undo
      // a layout that is already the answer, so it stays off until asked for.
      const LAYOUT_FROZEN     = {layout_frozen_js};

      const HAS_FT = !!POOLS.sim_ft;
      Object.keys(POOLS).forEach(k => {{ POOLS[k].cur = POOLS[k].default; }});

      let currentMode    = POOLS.sim ? "sim" : (Object.keys(POOLS)[0] || "sim");
      let currentEmbType = "orig";   // "orig" | "ft"
      let displayBudget  = MAX_DISPLAY_EDGES;

      const thrButtons  = document.getElementById("thr-buttons");
      const thrLabel    = document.getElementById("threshold-label");
      const edgeCountEl = document.getElementById("edge-count");
      const budgetSel   = document.getElementById("edge-budget-select");

      function poolKey() {{
        if (currentMode === "sim" && currentEmbType === "ft" && HAS_FT) return "sim_ft";
        return currentMode;
      }}
      function activePool() {{ return POOLS[poolKey()]; }}
      function clamp01(v) {{ return v < 0 ? 0 : (v > 1 ? 1 : v); }}

      function makeEdge(pool, e, i) {{
        const w = e[2];
        // A count pool (shared keywords, shared references) normalises against
        // its own maximum; a similarity pool against its own floor and span.
        // For a ranked pool that floor is the pool's own minimum weight, so no
        // length can come out negative however far below a threshold it sits.
        const nd = pool.kind === "count"
          ? 1 - w / (pool.max || 1)
          : 1 - clamp01((w - pool.min) / pool.range);
        const edge = {{
          id: i, from: e[0], to: e[1],
          length: Math.max(1, nd * nd * 400),
          width: pool.kind === "count"
            ? Math.max(1, Math.round(4 * w / (pool.max || 1) + 1))
            : 4,
          color: {{color: pool.color, highlight: "rgba(255,200,50,0.9)"}},
        }};
        if (pool.titlePrefix) {{
          edge.title = pool.titlePrefix +
            (pool.titleDecimals ? w.toFixed(pool.titleDecimals) : w);
        }}
        return edge;
      }}

      function applyEdges() {{
        if (!window.visEdges || !window.visNetwork) return;
        const pool = activePool();
        let passing = pool ? pool.edges.filter(e => e[2] >= pool.cur) : [];
        const total = passing.length;
        if (total > displayBudget) {{
          // Strongest first: a budget should cost the weakest edges, not an
          // arbitrary slice of the pool.  `filter` already returned a fresh
          // array, so sorting it in place copies nothing.
          passing = passing.sort((a, b) => b[2] - a[2]).slice(0, displayBudget);
        }}
        const edges = passing.map((e, i) => makeEdge(pool, e, i));
        window.visEdges.clear();
        window.visEdges.add(edges);
        // One format for both branches: a reader should not have to notice
        // that "98632 edges" and "2,500 of 9,669 edges" count the same things.
        edgeCountEl.textContent = (total > edges.length
          ? edges.length.toLocaleString() + " of " + total.toLocaleString()
          : edges.length.toLocaleString()) + " edges";
        if (LAYOUT_FROZEN) return;
        // Run background stabilization then auto-freeze when done
        physicsEnabled = true;
        window.visNetwork.setOptions({{ physics: {{ enabled: true }} }});
        window.visNetwork.stabilize(500);
        const btn = document.getElementById("btn-physics");
        btn.textContent = "⏸ Freeze";
        btn.classList.remove("active");
      }}

      function buildThrButtons() {{
        thrButtons.innerHTML = "";
        const pool = activePool();
        (pool ? pool.steps : []).forEach(val => {{
          const btn = document.createElement("button");
          btn.className = "thr-btn" + (val === pool.cur ? " active" : "");
          btn.textContent = pool.decimals ? val.toFixed(pool.decimals) : val;
          btn.onclick = () => {{ pool.cur = val; buildThrButtons(); applyEdges(); }};
          thrButtons.appendChild(btn);
        }});
        thrLabel.textContent = pool ? pool.label : "No edges to show";
        edgeCountEl.textContent = "";
      }}

      // "Edges drawn": the reader trades detail for responsiveness without
      // re-exporting.  It starts at the exported budget, so below the gate it
      // changes nothing about what is drawn.
      function buildBudgetOptions() {{
        // Halvings of the exported budget rather than a fixed ladder: a
        // hardcoded one filtered to values below the budget offers nothing at
        // all when the budget is itself small, which is the one case where a
        // reader most wants to draw less.
        const offered = [MAX_DISPLAY_EDGES];
        for (let v = MAX_DISPLAY_EDGES; offered.length < 8; ) {{
          const next = Math.floor(v / 2);
          if (next < 50 || next === v) break;
          offered.push(next);
          v = next;
        }}
        offered.reverse();
        budgetSel.innerHTML = "";
        offered.forEach(v => {{
          const opt = document.createElement("option");
          opt.value = String(v);
          opt.textContent = v.toLocaleString();
          budgetSel.appendChild(opt);
        }});
        budgetSel.value = String(MAX_DISPLAY_EDGES);
        budgetSel.addEventListener("change", function() {{
          displayBudget = Number(this.value) || MAX_DISPLAY_EDGES;
          applyEdges();
        }});
      }}

      const MODE_BUTTONS = {{sim: "btn-sim", kw: "btn-kw",
                            cp: "btn-cp", tfidf: "btn-tfidf"}};

      function updateModeButtons() {{
        Object.keys(MODE_BUTTONS).forEach(mode => {{
          const btn = document.getElementById(MODE_BUTTONS[mode]);
          btn.style.display = POOLS[mode] ? "" : "none";
          btn.classList.toggle("active", mode === currentMode);
        }});
      }}

      function buildModeNotes() {{
        const el = document.getElementById("mode-notes");
        const names = {{sim: "Similarity", sim_ft: "Fine-tuned", tfidf: "TF-IDF",
                       kw: "Keywords", cp: "Coupling"}};
        const keys = Object.keys(MODE_NOTES);
        if (!keys.length) return;
        el.innerHTML = keys.map(k =>
          '<div class="mode-note"><b>' + (names[k] || k) + ' not shown.</b> '
          + escapeHtml(MODE_NOTES[k]) + '</div>').join("");
        el.style.display = "block";
      }}

      function switchEmb(type) {{
        if (type === currentEmbType) return;
        const previous = activePool();
        currentEmbType = type;
        const pool = activePool();
        // Carry the reader's cut across when the other pool offers it — which
        // it does whenever both spaces are thresholded, as they are by
        // default.  A ranked pool has steps of its own and keeps them.
        if (pool && previous && pool.steps.indexOf(previous.cur) >= 0) {{
          pool.cur = previous.cur;
        }}
        document.getElementById("btn-emb-orig").classList.toggle("active", type === "orig");
        document.getElementById("btn-emb-ft").classList.toggle("active", type === "ft");
        buildThrButtons();
        applyEdges();
      }}

      function updateEmbToggleVisibility() {{
        const show = currentMode === "sim" && HAS_FT;
        ["btn-emb-orig","btn-emb-ft","emb-sep"].forEach(id => {{
          document.getElementById(id).style.display = show ? "" : "none";
        }});
      }}

      function switchMode(mode) {{
        if (mode === currentMode || !POOLS[mode]) return;
        currentMode = mode;
        updateModeButtons();
        updateEmbToggleVisibility();
        buildThrButtons();
        applyEdges();
      }}

      // A mode's button is shown only when its pool is in the file; the reason
      // a missing one is missing is in #mode-notes.
      updateModeButtons();
      updateEmbToggleVisibility();
      buildBudgetOptions();
      buildModeNotes();
      buildThrButtons();
      if (LAYOUT_FROZEN) {{
        const pb = document.getElementById("btn-physics");
        pb.textContent = "▶ Resume";
        pb.classList.add("active");
      }}

      // ── Paper detail panel ──
      function escapeHtml(s) {{
        return String(s).replace(/[&<>"]/g, c =>
          ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}})[c]);
      }}

      function showPaperPanel(nodeId) {{
        const meta = NODE_META[String(nodeId)];
        if (!meta) return;

        document.getElementById("paper-panel-title").textContent = meta.title || ("Paper " + nodeId);

        const doi = meta.doi;
        document.getElementById("paper-panel-meta").innerHTML =
          (meta.authors ? `<div>${{meta.authors}}</div>` : "") +
          (meta.year    ? `<div>Year: ${{meta.year}}</div>` : "") +
          (doi          ? `<div>DOI: <a href="https://doi.org/${{doi}}" target="_blank">${{doi}}</a></div>` : "");

        PANEL_SECTIONS.forEach(section => section(nodeId));

        let rows = "";
        Object.entries(CLUSTER_DATA).forEach(([key, data]) => {{
          const cid   = data.nodes[String(nodeId)] ?? -1;
          const color = data.palette[String(cid)] || "#333345";
          let label;
          if (cid < 0) {{
            label = "Noise";
          }} else {{
            const raw = data.leg_labels[String(cid)];
            label = raw || ("Cluster " + cid);
          }}
          rows += `<tr>
            <td>${{data.label}}</td>
            <td><span class="pp-badge" style="background:${{color}}">${{label}}</span></td>
          </tr>`;
        }});
        document.getElementById("paper-panel-clusters").innerHTML = rows;

        const page = PAPER_PAGES[Number(nodeId)] || (nodeId + ".html");
        document.getElementById("paper-panel-link").href = `{paper_pages_href}${{page}}`;
        document.getElementById("paper-panel").classList.add("open");
      }}

      function hidePaperPanel() {{
        document.getElementById("paper-panel").classList.remove("open");
      }}

      // ── Node tooltips ──
      // Built here, once, from NODE_META rather than written into the node
      // DataSet: the exporter would otherwise ship the same title, authors,
      // year and DOI twice — once as markup per node and once as metadata.
      function applyTooltips() {{
        if (!window.visNodes) return;
        const updates = [];
        window.visNodes.forEach(n => {{
          const m = NODE_META[String(n.id)];
          if (!m) return;
          updates.push({{ id: n.id, title:
            "<b>" + m.title + "</b><br>" + m.authors +
            "<br>Year: " + m.year + "<br>DOI: " + m.doi }});
        }});
        window.visNodes.update(updates);
      }}

      // ── Physics stop/resume toggle ──
      let physicsEnabled = !LAYOUT_FROZEN;
      function togglePhysics() {{
        physicsEnabled = !physicsEnabled;
        if (!window.visNetwork) return;
        window.visNetwork.setOptions({{ physics: {{ enabled: physicsEnabled }} }});
        const btn = document.getElementById("btn-physics");
        btn.textContent  = physicsEnabled ? "⏸ Freeze" : "▶ Resume";
        btn.classList.toggle("active", !physicsEnabled);
      }}

      // Attach handlers once the network is ready, then draw the first view.
      // The page draws it itself — the exporter no longer ships a second,
      // pre-rendered copy of the edge list for vis.js to open with.
      (function waitForNetwork() {{
        if (window.visNetwork) {{
          window.visNetwork.on("click", function(params) {{
            if (params.nodes.length > 0) showPaperPanel(params.nodes[0]);
          }});
          // Auto-freeze after every stabilization (initial load + edge changes)
          window.visNetwork.on("stabilizationIterationsDone", function() {{
            physicsEnabled = false;
            window.visNetwork.setOptions({{ physics: {{ enabled: false }} }});
            const bar = document.getElementById("loadingBar");
            if (bar) bar.style.display = "none";
            const btn = document.getElementById("btn-physics");
            btn.textContent = "▶ Resume";
            btn.classList.add("active");
          }});
          applyTooltips();
          applyEdges();
          if (LAYOUT_FROZEN) {{
            // Nothing stabilises when physics never runs, so the
            // `stabilization.fit` that normally frames the graph never fires —
            // and a layout scaled into its own box would open at vis.js's
            // default zoom, mostly off-screen.  Frame it once, here.
            window.visNetwork.fit();
          }}
        }} else {{
          setTimeout(waitForNetwork, 100);
        }}
      }})();
    </script>
    """

    html = html.replace("</body>", injection + "</body>")

    print(f"Writing {args.output}…")
    CFG.ensure_output_dir()
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Done → {args.output}")
    try:
        print(f"Resolved configuration recorded in {CFG.record_resolved()}")
    except OSError as exc:                      # never fail an export over this
        print(f"  (could not record resolved configuration: {exc})")
    print("\nEmbed in your webpage with:")
    print(f'  <iframe src="{args.output}" width="100%" height="800px" frameborder="0"></iframe>')


if __name__ == "__main__":
    main()
