"""
Generate a standalone HTML graph using pyvis (vis.js).
Embed in any webpage with:
    <iframe src="graph.html" width="100%" height="800px" frameborder="0"></iframe>

Every input path, the output filename, the per-paper-page directory and the
per-space thresholds come from the corpus configuration (see corpus_config.py).

Node ids are row numbers because that is how the embedding arrays and the
pre-computed edge lists are addressed. Everything else goes through the paper's
identifier: external classifications are joined on it (records naming a paper
this corpus does not hold are counted and reported), and the link to a paper's
detail page is built from it, matching export_paper_pages.py's papers/{id}.html.

Usage:
    uv run python3 export_html.py
    uv run python3 export_html.py --threshold 0.75 --output my_graph.html
    uv run python3 export_html.py --config other_corpus.toml
"""
import argparse
import colorsys
import csv
import json
import os
import re
import numpy as np
import pandas as pd
from pyvis.network import Network
from tqdm import tqdm

import corpus_config
import graph_construction
import paper_identity

CFG = corpus_config.load_or_exit()

EMBEDDINGS_FILE    = CFG.artifact("semantic_embeddings")
EMBEDDINGS_FT_FILE = CFG.artifact("finetuned_embeddings")
TFIDF_FILE         = CFG.artifact("lexical_embeddings")
INDEX_FILE         = CFG.artifact("index")
THESES_FILE        = CFG.artifact("annotations")
KEYWORDS_FILE      = CFG.artifact("keywords")
CLUSTERS_FILE      = CFG.artifact("clusters")
COUPLING_FILE      = CFG.artifact("coupling_npz")
TOPIC_LABELS_FILE       = CFG.artifact("topic_labels")
TOPIC_LABELS_FT_FILE    = CFG.artifact("topic_labels_ft")
TOPIC_LABELS_TFIDF_FILE = CFG.artifact("topic_labels_lexical")
# Directory of per-paper pages, as linked from the graph (export_paper_pages.py
# writes them there — one configuration key, so the two cannot disagree).
PAPER_PAGES_DIR = CFG.artifact("paper_pages_dir")
GRAPH_HTML      = CFG.artifact("graph_html")

YEAR_MIN = int(CFG.get("viewer.year_min", 1987))
YEAR_MAX = int(CFG.get("viewer.year_max", 2025))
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


def year_to_color(year_str: str) -> str:
    try:
        y = int(year_str)
    except (ValueError, TypeError):
        return "#888888"
    t = max(0.0, min(1.0, (y - YEAR_MIN) / (YEAR_MAX - YEAR_MIN)))
    r = int(30  + t * 220)
    g = int(100 - t * 60)
    b = int(220 - t * 190)
    return f"#{r:02x}{g:02x}{b:02x}"


def slugify(text: str) -> str:
    text = text.lower().rstrip(".")
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text[:60]


def load_thesis_data():
    """Load thesis pair classifications. Returns (pairs_list, node_data_dict) or ([], {})."""
    if not os.path.exists(THESES_FILE):
        print(f"  No {THESES_FILE} found — thesis selector will be disabled.")
        return [], {}

    try:
        from theses import THESIS_PAIRS
    except ImportError:
        print("  No theses.py found — thesis selector will be disabled.")
        return [], {}

    with open(THESES_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    node_data = {}
    for i, row in enumerate(rows):
        node_data[i] = {}
        for pair in THESIS_PAIRS:
            key    = pair["key"]
            stance = row.get(f"{key}__stance", "")
            score  = row.get(f"{key}__score", "0") or "0"
            if stance:
                node_data[i][key] = {"stance": stance, "score": float(score)}

    theses_list = [
        {"key": p["key"], "pro": p["pro"], "con": p["con"]}
        for p in THESIS_PAIRS
    ]
    print(f"  Loaded thesis classifications for {len(rows)} nodes, {len(THESIS_PAIRS)} pairs.")
    return theses_list, node_data


def iter_clf_records(source: str, path: str):
    """Yield (paper_key, thesis_id, classification, reason, pos_label, neg_label)
    from a classification file. Two formats are supported:
      * JSON array  (Claude/Gemini): one record per paper × thesis, with
        paper_key / thesis_id / classification / reason / thesis_positive / thesis_negative
      * JSONL       (Fable): one line per paper,
        {"id": key, "theses": {tid: {"output": …, "justification": …}}};
        thesis labels are not in the file, so they come from theses.py.
    """
    if path.endswith(".jsonl"):
        try:
            from theses import THESIS_PAIRS
        except ImportError:
            THESIS_PAIRS = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = rec.get("id") or rec.get("paper_key")
                for tid, val in (rec.get("theses") or {}).items():
                    clf = val.get("output") if isinstance(val, dict) else val
                    if not clf:
                        continue
                    pair = (THESIS_PAIRS[int(tid) - 1]
                            if 0 < int(tid) <= len(THESIS_PAIRS) else None)
                    yield (key, str(tid), clf,
                           val.get("justification", "") if isinstance(val, dict) else "",
                           pair["pro"] if pair else "", pair["con"] if pair else "")
        return

    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    for r in raw:
        yield (r["paper_key"], str(r["thesis_id"]), r["classification"],
               r.get("reason", ""), r["thesis_positive"], r["thesis_negative"])


def load_clf_data(paper_ids):
    """Load LLM (Claude/Gemini/Fable) classification files.
    Returns (clf_node_data, clf_reasons, thesis_labels, sources) where:
      clf_node_data:   {str(node_id): {str(thesis_id): {source: classification}}}
      clf_reasons:     {str(node_id): {str(thesis_id): {source: reason}}}
      thesis_labels:   {str(thesis_id): {"pos": ..., "neg": ...}}
      sources:         list of available source names

    The join is on the paper's identifier — what these files carry as
    `paper_key` / `id` — resolved to a node through the index's paper_id column.
    Records naming an identifier this corpus does not hold are counted and
    reported; they can never land on whichever paper happens to occupy that row.

    Reasons are kept in a separate map so the (much smaller) classification map
    stays cheap to scan in the node-colouring loop.
    """
    sources = CFG.annotation_sources()
    available = {src["name"]: src["path"] for src in sources}
    if not available:
        print("  No LLM classification files found — clf coloring disabled.")
        return {}, {}, {}, []

    id_to_node = {pid: str(i) for i, pid in enumerate(paper_ids) if pid}
    if not id_to_node:
        print("  No paper identifiers available — clf coloring disabled. Run "
              "migrate_identity.py to attach identifiers to existing artifacts.")
        return {}, {}, {}, []

    clf_node_data = {}  # node_id_str -> {thesis_id_str -> {source: classification}}
    clf_reasons   = {}  # node_id_str -> {thesis_id_str -> {source: reason}}
    thesis_labels = {}  # thesis_id_str -> {"pos": ..., "neg": ...}
    unmatched     = paper_identity.UnmatchedAnnotations()

    for source, path in available.items():
        n_src = 0
        for key, tid, clf, reason, pos, neg in iter_clf_records(source, path):
            nid = id_to_node.get(str(key or "").strip())
            if nid is None:
                unmatched.record(source, key)
                continue
            clf_node_data.setdefault(nid, {}).setdefault(tid, {})[source] = clf
            if reason:
                clf_reasons.setdefault(nid, {}).setdefault(tid, {})[source] = reason
            n_src += 1
            if tid not in thesis_labels and pos:
                thesis_labels[tid] = {"pos": pos, "neg": neg}
        print(f"    {source}: {n_src} classifications from {path}")

    if unmatched.total:
        print(f"  {unmatched.total} classification(s) name an identifier absent "
              "from this corpus — skipped:")
        unmatched.report()

    print(f"  LLM clf data: {len(clf_node_data)} nodes, sources: {list(available)}")
    return clf_node_data, clf_reasons, thesis_labels, list(available.keys())


def cluster_to_color(cid: int) -> str:
    """Map a cluster ID to a hex colour. Noise (-1) → gray."""
    if cid < 0:
        return "#555566"
    # Golden-angle hue stepping gives maximally distinct colours
    hue = (cid * 137.508) % 360
    r, g, b = colorsys.hls_to_rgb(hue / 360, 0.55, 0.70)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def load_cluster_data():
    """Return dict of {method: (node_clusters, palette)} or {}."""
    if not os.path.exists(CLUSTERS_FILE):
        print(f"  No {CLUSTERS_FILE} found — cluster colouring will be disabled.")
        return {}
    df = pd.read_csv(CLUSTERS_FILE, dtype={paper_identity.ID_COLUMN: str})
    # Cluster assignments are read by row, so the cluster table must be in the
    # index's order. Check that by identifier — a silently reordered table would
    # colour every node with another paper's cluster.
    _, _, problems = paper_identity.ensure_frame_identity(df, CFG, table=CLUSTERS_FILE)
    for problem in problems:
        print(f"  warning: {problem}")

    # Load BERTopic labels if available
    topic_labels = {}
    if os.path.exists(TOPIC_LABELS_FILE):
        with open(TOPIC_LABELS_FILE, encoding="utf-8") as f:
            topic_labels = json.load(f)
    topic_labels_ft = {}
    if os.path.exists(TOPIC_LABELS_FT_FILE):
        with open(TOPIC_LABELS_FT_FILE, encoding="utf-8") as f:
            topic_labels_ft = json.load(f)
    topic_labels_tfidf = {}
    if os.path.exists(TOPIC_LABELS_TFIDF_FILE):
        with open(TOPIC_LABELS_TFIDF_FILE, encoding="utf-8") as f:
            topic_labels_tfidf = json.load(f)

    result = {}
    for col, label in [("cluster_embeddings",         "Clusters (embeddings)"),
                        ("cluster_keywords",            "Clusters (keywords)"),
                        ("cluster_stance",              "Clusters (stance)"),
                        ("cluster_louvain_embeddings",  "Clusters (Louvain, emb.)"),
                        ("cluster_louvain_keywords",    "Clusters (Louvain, keywords)"),
                        ("cluster_topic",               "Topics (BERTopic)"),
                        ("cluster_embeddings_ft",        "Clusters (emb., fine-tuned)"),
                        ("cluster_louvain_embeddings_ft","Clusters (Louvain, emb. FT)"),
                        ("cluster_topic_ft",             "Topics BERTopic (fine-tuned)"),
                        ("cluster_tfidf",                "Clusters (TF-IDF)"),
                        ("cluster_louvain_tfidf",        "Clusters (Louvain, TF-IDF)"),
                        ("cluster_topic_tfidf",          "Topics BERTopic (TF-IDF)")]:
        if col not in df.columns:
            continue
        node_clusters = {i: int(c) for i, c in enumerate(df[col])}
        unique_ids    = sorted(set(c for c in node_clusters.values() if c >= 0))
        palette       = {cid: cluster_to_color(cid) for cid in unique_ids}
        palette[-1]   = cluster_to_color(-1)
        # For topic clustering, use keyword labels in the legend
        if col == "cluster_topic_tfidf" and topic_labels_tfidf:
            leg_labels = {str(cid): topic_labels_tfidf.get(str(cid), f"Topic {cid}") for cid in unique_ids}
            leg_labels["-1"] = topic_labels_tfidf.get("-1", "Noise")
        elif col == "cluster_topic_ft" and topic_labels_ft:
            leg_labels = {str(cid): topic_labels_ft.get(str(cid), f"Topic {cid}") for cid in unique_ids}
            leg_labels["-1"] = topic_labels_ft.get("-1", "Noise")
        elif col == "cluster_topic" and topic_labels:
            leg_labels = {str(cid): topic_labels.get(str(cid), f"Topic {cid}") for cid in unique_ids}
            leg_labels["-1"] = topic_labels.get("-1", "Noise")
        else:
            leg_labels = {}
        result[col] = {"label": label, "nodes": node_clusters,
                       "palette": palette, "leg_labels": leg_labels}
        print(f"  {label}: {len(unique_ids)} clusters")
    return result


def build_similarity_edges(embeddings, sim_min, space):
    """Return compact list of [from, to, sim_value] for `space`'s edges.

    How the edges are chosen is that space's business: `[spaces.<space>]`
    selects the threshold strategy (every pair at or above `sim_min`, which is
    the space's `viewer_min`) or the kNN strategy (each row's nearest
    neighbours, which is what bounds the edge count on a large corpus).
    graph_construction builds them a row block at a time, so no N x N matrix is
    allocated here however big the corpus is.  Edge visual properties are still
    computed client-side to keep the file small.
    """
    how = graph_construction.describe(CFG, space, sim_min)
    print(f"Computing {space} similarity edges ({how})…")
    if graph_construction.strategy_for(CFG, space) == "knn":
        # The viewer is still a threshold viewer: its slider offers this
        # space's viewer_steps, it drops any edge below the threshold in force
        # and it normalises edge length against viewer_min.  A kNN pool holds
        # edges below viewer_min — that is the point of kNN — so those are
        # embedded but hidden at the very first step, and their normalised
        # length goes negative.  Teaching the viewer about kNN is story 5.
        print(f"  warning: [spaces.{space}].strategy = \"knn\", but the viewer "
              f"filters by threshold: edges below viewer_min ({sim_min}) are "
              "embedded yet hidden at every slider step, and their lengths "
              "normalise negative. The kNN pool is correct; its display is "
              "not — teaching the viewer about kNN is story 5.")
    edges = [[i, j, round(w, 4)] for i, j, w in
             graph_construction.iter_edges_for_space(
                 CFG, space, embeddings, threshold=sim_min)]
    print(f"  {len(edges)} similarity edges pre-computed ({how})")
    return edges


def build_keyword_edges(n_nodes):
    """Return compact list of [from, to, shared_count] for all pairs with shared>=1.
    Edge visual properties are computed client-side to keep the file small."""
    print("Computing keyword overlap edges…")
    if not os.path.exists(KEYWORDS_FILE):
        print("  No keywords file found — skipping.")
        return [], 0
    with open(KEYWORDS_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    kw_sets = [
        set(k.strip().lower() for k in (row.get("keywords") or "").split(";") if k.strip())
        for row in rows
    ]
    edges = []
    for i in range(len(kw_sets)):
        for j in range(i + 1, len(kw_sets)):
            w = len(kw_sets[i] & kw_sets[j])
            if w >= 1:
                edges.append([i, j, w])
    max_shared = max(e[2] for e in edges) if edges else 1
    print(f"  {len(edges)} keyword edges pre-computed (min shared=1), max shared={max_shared}")
    return edges, max_shared


def build_coupling_edges():
    """Return compact list of [from, to, shared_refs] from the precomputed
    bibliographic-coupling matrix, plus the maximum coupling score.
    Edge visual properties are computed client-side to keep the file small."""
    print("Loading bibliographic coupling edges…")
    if not os.path.exists(COUPLING_FILE):
        print("  No coupling file found — skipping.")
        return [], 0
    import scipy.sparse as sp
    mat = sp.load_npz(COUPLING_FILE).tocoo()
    # Matrix is symmetric; keep the upper triangle only.
    edges = [[int(i), int(j), int(s)]
             for i, j, s in zip(mat.row, mat.col, mat.data) if i < j]
    max_coupling = max((e[2] for e in edges), default=1)
    print(f"  {len(edges)} coupling edges (min shared refs=1), max shared={max_coupling}")
    return edges, max_coupling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    default_threshold = float(CFG.get("spaces.semantic.viewer_default", 0.93))
    parser.add_argument("--threshold", type=float, default=default_threshold,
                        help="Minimum cosine similarity for similarity edges "
                             f"(default: {default_threshold})")
    parser.add_argument("--output", default=GRAPH_HTML,
                        help=f"Output HTML file (default: {GRAPH_HTML})")
    args = parser.parse_args()

    # Relative href from the graph page to a paper page, e.g. "papers/".
    paper_pages_href = (os.path.relpath(PAPER_PAGES_DIR,
                                        os.path.dirname(os.path.abspath(args.output)))
                        .replace(os.sep, "/") + "/")

    print("Loading data…")
    embeddings = np.load(EMBEDDINGS_FILE).astype(np.float32)
    index = pd.read_csv(
        INDEX_FILE, dtype={paper_identity.ID_COLUMN: str}).fillna("")

    # Node id → paper identifier. The index is the authority for this mapping:
    # node ids address the embedding rows, the identifier says which paper each
    # one is, and every join and link below goes through the identifier.
    index, id_how, id_problems = paper_identity.ensure_frame_identity(
        index, CFG, table=INDEX_FILE)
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
        print(f"  warning: {INDEX_FILE} named {len(paper_pages)} papers but "
              f"{len(index)} nodes were loaded — per-paper links fall back to "
              "positional filenames")
        paper_ids = [""] * len(index)
        paper_pages = [f"{i}.html" for i in range(len(index))]

    theses_list, thesis_node_data = load_thesis_data()
    clf_node_data, clf_reasons, clf_thesis_labels, clf_sources = load_clf_data(paper_ids)
    cluster_data = load_cluster_data()

    sim_edges            = build_similarity_edges(embeddings, SIM_PRECOMPUTE_MIN,
                                                  "semantic")
    kw_edges, max_shared = build_keyword_edges(len(index))
    cp_edges, max_coupling = build_coupling_edges()

    sim_edges_ft = []
    if os.path.exists(EMBEDDINGS_FT_FILE):
        print("Loading fine-tuned embeddings…")
        embeddings_ft = np.load(EMBEDDINGS_FT_FILE).astype(np.float32)
        sim_edges_ft = build_similarity_edges(embeddings_ft, SIM_PRECOMPUTE_MIN,
                                              "finetuned")
    else:
        print(f"  {EMBEDDINGS_FT_FILE} not found — FT edges disabled.")

    tfidf_edges = []
    if os.path.exists(TFIDF_FILE):
        print("Loading TF-IDF embeddings…")
        embeddings_tfidf = np.load(TFIDF_FILE).astype(np.float32)
        tfidf_edges = build_similarity_edges(embeddings_tfidf,
                                             TFIDF_PRECOMPUTE_MIN, "lexical")
    else:
        print(f"  {TFIDF_FILE} not found — TF-IDF edges disabled.")

    print("Building graph…")
    net = Network(
        height="98vh", width="100%",
        bgcolor="#0e1117", font_color="white",
        notebook=False, cdn_resources="in_line",
    )
    net.set_options("""
    {
      "nodes": { "font": { "size": 9, "color": "white" } },
      "edges": { "smooth": false },
      "interaction": {
        "hover": true,
        "tooltipDelay": 100,
        "zoomView": true,
        "zoomSpeed": 0.5,
        "navigationButtons": true
      },
      "physics": {
        "solver": "forceAtlas2Based",
        "forceAtlas2Based": {
          "springLength": 100,
          "springConstant": 0.08,
          "gravitationalConstant": -120,
          "centralGravity": 0.01,
          "damping": 0.9
        },
        "stabilization": { "iterations": 500, "fit": true }
      }
    }
    """)

    for i, row in index.iterrows():
        tooltip = (
            f"<b>{row.get('title', '')}</b><br>"
            f"{row.get('authors', '')}<br>"
            f"Year: {row.get('year', '')}<br>"
            f"DOI: {row.get('doi', '')}"
        )
        net.add_node(
            i,
            label=str(row.get("year", "")),
            title=tooltip,
            size=12,
            color=year_to_color(row.get("year", "")),
        )

    # Add similarity edges at default threshold for initial view
    sim_range = max(1.0 - SIM_PRECOMPUTE_MIN, 1e-6)
    for e in tqdm([e for e in sim_edges if e[2] >= args.threshold], desc="Adding edges"):
        nd = (e[2] - SIM_PRECOMPUTE_MIN) / sim_range
        length = float(max(1, (1.0 - nd) ** 2 * 400))
        net.add_edge(e[0], e[1], length=length, width=4,
                     color={"color": "rgba(180,180,255,0.25)", "highlight": "rgba(255,200,50,0.9)"})

    print(f"Graph: {len(index)} nodes, {len(sim_edges)} sim edges, "
          f"{len(kw_edges)} keyword edges, {len(cp_edges)} coupling edges")

    html = net.generate_html()

    # Expose vis.js DataSets and network as globals
    html = html.replace(
        "nodes = window.visNodes = new vis.DataSet(",
        "nodes = window.visNodes = new vis.DataSet(",
    )
    html = html.replace(
        "nodes = new vis.DataSet(",
        "nodes = window.visNodes = new vis.DataSet(",
    )
    html = html.replace(
        "edges = new vis.DataSet(",
        "edges = window.visEdges = new vis.DataSet(",
    )
    html = html.replace(
        "network = new vis.Network(",
        "network = window.visNetwork = new vis.Network(",
    )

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

    # Build thesis node colours lookup: node_id → {thesis_key → label}
    thesis_colors_js = json.dumps(thesis_node_data, ensure_ascii=False)
    theses_meta_js   = json.dumps(theses_list, ensure_ascii=False)

    # Build original colours lookup from index
    orig_colors = {i: year_to_color(str(row.get("year", "")))
                   for i, row in index.iterrows()}
    orig_colors_js = json.dumps(orig_colors)

    # LLM classification data for JS
    clf_node_data_js    = json.dumps(clf_node_data, ensure_ascii=False)
    clf_reasons_js      = json.dumps(clf_reasons, ensure_ascii=False)
    clf_thesis_labels_js = json.dumps(clf_thesis_labels, ensure_ascii=False)
    clf_sources_js      = json.dumps(clf_sources)
    clf_source_labels = {src["name"]: src["label"] for src in CFG.annotation_sources()}
    clf_source_labels_js = json.dumps({s: clf_source_labels.get(s, s.title())
                                       for s in clf_sources})
    # One <option> / <th> per available LLM source — the set is data-driven.
    clf_source_options = "\n        ".join(
        f'<option value="{s}">{clf_source_labels.get(s, s.title())}</option>'
        for s in clf_sources)
    clf_header_cells = "\n              ".join(
        '<th style="color:#404080;font-size:0.72rem;font-weight:normal;text-align:center;'
        f'padding:2px 5px;border-bottom:1px solid #1a1c2a">{clf_source_labels.get(s, s.title())}</th>'
        for s in clf_sources)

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

    # Compact edge arrays for JS
    sim_edges_js    = json.dumps(sim_edges)
    sim_edges_ft_js = json.dumps(sim_edges_ft)
    tfidf_edges_js  = json.dumps(tfidf_edges)
    kw_edges_js     = json.dumps(kw_edges)
    cp_edges_js     = json.dumps(cp_edges)
    sim_steps_js    = json.dumps(SIM_STEPS)
    tfidf_steps_js  = json.dumps(TFIDF_STEPS)
    kw_steps_js     = json.dumps(KW_STEPS)
    cp_steps_js     = json.dumps(CP_STEPS)
    max_shared_js   = json.dumps(max_shared)
    max_coupling_js = json.dumps(max_coupling)
    paper_pages_js  = json.dumps(paper_pages)
    has_ft_js       = json.dumps(bool(sim_edges_ft))
    has_tfidf_js    = json.dumps(bool(tfidf_edges))
    has_cp_js       = json.dumps(bool(cp_edges))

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
      #thesis-legend, #cluster-legend {{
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
      .pp-badge-click {{ cursor: pointer; }}
      .pp-badge-click:hover {{ box-shadow: 0 0 0 2px rgba(150,150,255,0.55); }}
      #paper-panel-body tr.pp-reason td {{
        color: #9a9ac8; font-size: 0.74rem; line-height: 1.55; text-align: left;
        background: #10121e; padding: 7px 9px; width: auto;
      }}
      .pp-reason-src {{
        display: block; color: #6060b8; font-size: 0.66rem;
        text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px;
      }}
      #paper-panel-link {{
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
        <div class="pp-section-label">Classifications (LLM)</div>
        <div style="color:#3c3c72;font-size:0.68rem;margin:-2px 0 5px">
          click a badge for the model's justification
        </div>
        <table id="paper-panel-clf">
          <thead>
            <tr>
              <th style="color:#404080;font-size:0.72rem;font-weight:normal;text-align:left;padding:2px 5px;border-bottom:1px solid #1a1c2a">Thesis</th>
              {clf_header_cells}
            </tr>
          </thead>
          <tbody id="paper-panel-clf-body"></tbody>
        </table>
        <div class="pp-section-label">Cluster assignments</div>
        <table id="paper-panel-clusters"></table>
        <a id="paper-panel-link" href="#" target="_blank">Open full paper page →</a>
      </div>
    </div>

    <div id="left-overlay">
      <label>Colour nodes by</label>
      <select id="color-select">
        <option value="">— year (default) —</option>
      </select>

      <label style="margin-top:6px">Colour by classification</label>
      <select id="clf-source-select">
        <option value="">— none —</option>
        {clf_source_options}
      </select>
      <select id="clf-thesis-select" style="display:none">
        <option value="">— select thesis —</option>
      </select>

      <div id="clf-legend" style="display:none">
        <div><span class="leg-dot" style="background:#44dd88"></span><span id="clf-leg-pos">Positive</span></div>
        <div><span class="leg-dot" style="background:#ff4455"></span><span id="clf-leg-neg">Negative</span></div>
        <div><span class="leg-dot" style="background:#333348"></span>Neutral / not classified</div>
      </div>
      <div id="cluster-legend"></div>

      <div id="threshold-section">
        <label id="threshold-label">Similarity threshold</label>
        <div class="thr-buttons" id="thr-buttons"></div>
        <div class="edge-count" id="edge-count"></div>
      </div>
    </div>

    <script>
      const NODE_META         = {node_meta_js};
      const THESIS_NODE_DATA  = {thesis_colors_js};
      const THESES_META       = {theses_meta_js};
      const ORIG_COLORS       = {orig_colors_js};
      const CLUSTER_DATA      = {cluster_js};  // method_key → {{label, nodes, palette}}

      const CLF_NODE_DATA     = {clf_node_data_js};   // node_id → {{thesis_id → {{source → clf}}}}
      const CLF_REASONS       = {clf_reasons_js};     // node_id → {{thesis_id → {{source → reason}}}}
      const CLF_THESIS_LABELS = {clf_thesis_labels_js}; // thesis_id → {{pos, neg}}
      const CLF_SOURCES       = {clf_sources_js};       // e.g. ["claude","gemini","fable"]
      const CLF_SOURCE_LABELS = {clf_source_labels_js};
      // node id → the paper page written for that paper's identifier
      const PAPER_PAGES       = {paper_pages_js};

      const CLF_COLOR = {{
        "positive": {{ background: "#44dd88", border: "#22bb66" }},
        "negative": {{ background: "#ff4455", border: "#cc2233" }},
        "neutral":  {{ background: "#333348", border: "#444460" }},
      }};

      // Populate clf thesis dropdown
      const clfSourceSel = document.getElementById("clf-source-select");
      const clfThesisSel = document.getElementById("clf-thesis-select");
      Object.keys(CLF_THESIS_LABELS).sort((a,b) => Number(a)-Number(b)).forEach(tid => {{
        const labels = CLF_THESIS_LABELS[tid];
        const opt = document.createElement("option");
        opt.value = tid;
        const shortPos = labels.pos.length > 50 ? labels.pos.slice(0,50) + "…" : labels.pos;
        opt.textContent = `T${{tid}}: ${{shortPos}}`;
        clfThesisSel.appendChild(opt);
      }});

      // Hide clf-source-select if no clf data available
      if (CLF_SOURCES.length === 0) {{
        clfSourceSel.style.display = "none";
        clfSourceSel.previousElementSibling.style.display = "none"; // label
      }}

      // Populate colour-by dropdown with cluster options
      const colorSel = document.getElementById("color-select");
      Object.entries(CLUSTER_DATA).forEach(([key, val]) => {{
        const opt = document.createElement("option");
        opt.value = key;
        opt.textContent = val.label;
        colorSel.appendChild(opt);
      }});

      const STANCE_COLOR = {{
        "supports": {{ background: "#44dd88", border: "#22bb66" }},
        "opposes":  {{ background: "#ff4455", border: "#cc2233" }},
        "neutral":  {{ background: "#333348", border: "#444460" }},
      }};

      // ── Colour-by selector ──
      let currentColorMode = "";   // "" = year, "__cluster__" = cluster

      document.getElementById("color-select").addEventListener("change", function() {{
        currentColorMode = this.value;
        const isCluster = currentColorMode && CLUSTER_DATA[currentColorMode];
        const clfActive = !!(clfSourceSel.value && clfThesisSel.value);
        document.getElementById("cluster-legend").style.display =
          (isCluster && !clfActive) ? "block" : "none";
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
        const clfSource = clfSourceSel.value;
        const clfThesis = clfThesisSel.value;
        const updates = [];
        window.visNodes.forEach(n => {{
          const sid = String(n.id);
          if (clfSource && clfThesis) {{
            const clf   = CLF_NODE_DATA[sid]?.[clfThesis]?.[clfSource] || "neutral";
            const color = CLF_COLOR[clf] || CLF_COLOR["neutral"];
            const size  = clf !== "neutral" ? 16 : 8;
            updates.push({{ id: n.id, color, size }});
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

      // ── Graph mode switch + threshold buttons ──
      // Compact edge data: sim = [from, to, sim_value], kw = [from, to, shared_count]
      const SIM_EDGES    = {sim_edges_js};
      const SIM_EDGES_FT = {sim_edges_ft_js};
      const TFIDF_EDGES  = {tfidf_edges_js};
      const KW_EDGES     = {kw_edges_js};
      const CP_EDGES     = {cp_edges_js};
      const SIM_STEPS    = {sim_steps_js};
      const TFIDF_STEPS  = {tfidf_steps_js};
      const KW_STEPS     = {kw_steps_js};
      const CP_STEPS     = {cp_steps_js};
      const MAX_SHARED   = {max_shared_js};
      const MAX_COUPLING = {max_coupling_js};
      const SIM_MIN      = {SIM_PRECOMPUTE_MIN};
      const TFIDF_MIN    = {TFIDF_PRECOMPUTE_MIN};
      const HAS_FT       = {has_ft_js};
      const HAS_TFIDF    = {has_tfidf_js};
      const HAS_CP       = {has_cp_js};

      let currentMode   = "sim";
      let currentEmbType = "orig";   // "orig" | "ft"
      let currentSimThr = {args.threshold};
      let currentTfidfThr = {TFIDF_DEFAULT_THR};
      let currentKwThr  = {MIN_SHARED_KW};
      let currentCpThr  = {MIN_SHARED_REFS};

      const thrButtons  = document.getElementById("thr-buttons");
      const thrLabel    = document.getElementById("threshold-label");
      const edgeCountEl = document.getElementById("edge-count");

      function makeSimEdge(e, i) {{
        const sim = e[2];
        const nd  = (sim - SIM_MIN) / (1.0 - SIM_MIN);
        return {{
          id: i, from: e[0], to: e[1],
          length: Math.max(1, Math.pow(1 - nd, 2) * 400),
          width: 4,
          color: {{color: "rgba(180,180,255,0.25)", highlight: "rgba(255,200,50,0.9)"}},
        }};
      }}

      function makeTfidfEdge(e, i) {{
        // Normalise within a practical TF-IDF range so stronger lexical overlap
        // pulls papers closer; cosines above ~0.6 are treated as "very close".
        const sim = e[2];
        const nd  = Math.min(1, Math.max(0, (sim - TFIDF_MIN) / (0.6 - TFIDF_MIN)));
        return {{
          id: i, from: e[0], to: e[1],
          length: Math.max(1, Math.pow(1 - nd, 2) * 400),
          width: 4,
          color: {{color: "rgba(120,220,220,0.25)", highlight: "rgba(255,200,50,0.9)"}},
          title: "TF-IDF cosine: " + sim.toFixed(3),
        }};
      }}

      function makeKwEdge(e, i) {{
        const w  = e[2];
        const nd = 1 - w / MAX_SHARED;
        return {{
          id: i, from: e[0], to: e[1],
          length: Math.max(1, nd * nd * 400),
          width: Math.max(1, Math.round(4 * w / MAX_SHARED + 1)),
          color: {{color: "rgba(180,255,180,0.25)", highlight: "rgba(255,200,50,0.9)"}},
          title: "shared keywords: " + w,
        }};
      }}

      function makeCpEdge(e, i) {{
        const w  = e[2];
        const nd = 1 - w / MAX_COUPLING;
        return {{
          id: i, from: e[0], to: e[1],
          length: Math.max(1, nd * nd * 400),
          width: Math.max(1, Math.round(4 * w / MAX_COUPLING + 1)),
          color: {{color: "rgba(255,200,150,0.25)", highlight: "rgba(255,200,50,0.9)"}},
          title: "shared references: " + w,
        }};
      }}

      function applyEdges() {{
        if (!window.visEdges || !window.visNetwork) return;
        let edges;
        if (currentMode === "sim") {{
          const pool = (currentEmbType === "ft" && HAS_FT) ? SIM_EDGES_FT : SIM_EDGES;
          edges = pool.filter(e => e[2] >= currentSimThr).map(makeSimEdge);
        }} else if (currentMode === "tfidf") {{
          edges = TFIDF_EDGES.filter(e => e[2] >= currentTfidfThr).map(makeTfidfEdge);
        }} else if (currentMode === "cp") {{
          edges = CP_EDGES.filter(e => e[2] >= currentCpThr).map(makeCpEdge);
        }} else {{
          edges = KW_EDGES.filter(e => e[2] >= currentKwThr).map(makeKwEdge);
        }}
        window.visEdges.clear();
        window.visEdges.add(edges);
        edgeCountEl.textContent = edges.length + " edges";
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
        const steps  = currentMode === "sim"   ? SIM_STEPS
                     : currentMode === "tfidf" ? TFIDF_STEPS
                     : currentMode === "cp"    ? CP_STEPS : KW_STEPS;
        const active = currentMode === "sim"   ? currentSimThr
                     : currentMode === "tfidf" ? currentTfidfThr
                     : currentMode === "cp"    ? currentCpThr : currentKwThr;
        steps.forEach(val => {{
          const btn = document.createElement("button");
          btn.className = "thr-btn" + (val === active ? " active" : "");
          btn.textContent = (currentMode === "sim" || currentMode === "tfidf") ? val.toFixed(2) : val;
          btn.onclick = () => {{
            if (currentMode === "sim") currentSimThr = val;
            else if (currentMode === "tfidf") currentTfidfThr = val;
            else if (currentMode === "cp") currentCpThr = val;
            else currentKwThr = val;
            buildThrButtons();
            applyEdges();
          }};
          thrButtons.appendChild(btn);
        }});
        thrLabel.textContent = currentMode === "sim"   ? "Similarity threshold"
                             : currentMode === "tfidf" ? "TF-IDF cosine threshold"
                             : currentMode === "cp"    ? "Min shared references"
                             : "Min shared keywords";
        edgeCountEl.textContent = "";
      }}

      function switchEmb(type) {{
        if (type === currentEmbType) return;
        currentEmbType = type;
        document.getElementById("btn-emb-orig").classList.toggle("active", type === "orig");
        document.getElementById("btn-emb-ft").classList.toggle("active", type === "ft");
        applyEdges();
      }}

      function updateEmbToggleVisibility() {{
        const show = currentMode === "sim" && HAS_FT;
        ["btn-emb-orig","btn-emb-ft","emb-sep"].forEach(id => {{
          document.getElementById(id).style.display = show ? "" : "none";
        }});
      }}

      function switchMode(mode) {{
        if (mode === currentMode) return;
        currentMode = mode;
        document.getElementById("btn-sim").classList.toggle("active", mode === "sim");
        document.getElementById("btn-kw").classList.toggle("active", mode === "kw");
        document.getElementById("btn-cp").classList.toggle("active", mode === "cp");
        document.getElementById("btn-tfidf").classList.toggle("active", mode === "tfidf");
        updateEmbToggleVisibility();
        buildThrButtons();
        applyEdges();
      }}

      // Show the coupling-mode button only if coupling data is present
      if (HAS_CP) document.getElementById("btn-cp").style.display = "";
      // Show the TF-IDF-mode button only if TF-IDF embeddings are present
      if (HAS_TFIDF) document.getElementById("btn-tfidf").style.display = "";

      // Show emb toggle on load if FT embeddings present
      updateEmbToggleVisibility();

      buildThrButtons();

      // ── Classification selectors ──
      clfSourceSel.addEventListener("change", function() {{
        const source = this.value;
        clfThesisSel.style.display = source ? "" : "none";
        if (!source) {{
          clfThesisSel.value = "";
          document.getElementById("clf-legend").style.display = "none";
        }}
        applyColors();
      }});

      clfThesisSel.addEventListener("change", function() {{
        const source = clfSourceSel.value;
        const tid    = this.value;
        const show   = !!(source && tid);
        document.getElementById("clf-legend").style.display = show ? "block" : "none";
        document.getElementById("cluster-legend").style.display =
          show ? "none" : (currentColorMode && CLUSTER_DATA[currentColorMode] ? "block" : "none");
        if (show) {{
          const labels = CLF_THESIS_LABELS[tid];
          if (labels) {{
            document.getElementById("clf-leg-pos").textContent = labels.pos;
            document.getElementById("clf-leg-neg").textContent = labels.neg;
          }}
        }}
        applyColors();
      }});

      // ── Paper detail panel ──
      function escapeHtml(s) {{
        return String(s).replace(/[&<>"]/g, c =>
          ({{"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}})[c]);
      }}

      function toggleReason(id) {{
        const row = document.getElementById(id);
        if (row) row.hidden = !row.hidden;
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

        // Classification table (one column per LLM source, per thesis).
        // Badges with a justification are clickable and expand a reason row.
        let clfRows = "";
        const nodeReasons = CLF_REASONS[String(nodeId)] || {{}};
        Object.keys(CLF_THESIS_LABELS).sort((a,b) => Number(a)-Number(b)).forEach(tid => {{
          const labels   = CLF_THESIS_LABELS[tid];
          const nodeClf  = CLF_NODE_DATA[String(nodeId)]?.[tid] || {{}};
          let reasonRows = "";
          const cells = CLF_SOURCES.map(src => {{
            const clf = nodeClf[src] || "—";
            const bg  = CLF_COLOR[clf]?.background || "#222233";
            const reason = (nodeReasons[tid] || {{}})[src];
            if (!reason) {{
              return `<td style="text-align:center"><span class="pp-badge" style="background:${{bg}}">${{clf}}</span></td>`;
            }}
            const rid = `pp-reason-${{tid}}-${{src}}`;
            reasonRows += `<tr id="${{rid}}" class="pp-reason" hidden><td colspan="${{CLF_SOURCES.length + 1}}">`
              + `<span class="pp-reason-src">${{CLF_SOURCE_LABELS[src] || src}} · T${{tid}} ${{clf}}</span>`
              + `${{escapeHtml(reason)}}</td></tr>`;
            return `<td style="text-align:center"><span class="pp-badge pp-badge-click" `
              + `style="background:${{bg}}" onclick="toggleReason('${{rid}}')" `
              + `title="Click to show the model's justification">${{clf}}</span></td>`;
          }}).join("");
          const posShort = labels.pos.length > 40 ? labels.pos.slice(0,40) + "…" : labels.pos;
          clfRows += `<tr title="${{labels.pos}} / ${{labels.neg}}">
            <td style="font-size:0.75rem;color:#8080b0">T${{tid}}: ${{posShort}}</td>${{cells}}
          </tr>` + reasonRows;
        }});
        document.getElementById("paper-panel-clf-body").innerHTML = clfRows;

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

      // ── Physics stop/resume toggle ──
      let physicsEnabled = true;
      function togglePhysics() {{
        physicsEnabled = !physicsEnabled;
        if (!window.visNetwork) return;
        window.visNetwork.setOptions({{ physics: {{ enabled: physicsEnabled }} }});
        const btn = document.getElementById("btn-physics");
        btn.textContent  = physicsEnabled ? "⏸ Freeze" : "▶ Resume";
        btn.classList.toggle("active", !physicsEnabled);
      }}

      // Attach handlers once the network is ready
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
