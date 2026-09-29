"""
Summary comparison table for the paper graphs, one column per graph present:

    1. Bibliographic-coupling graph   (shared-reference counts from OpenAlex)
    2. TF-IDF lexical graph           (cosine similarity, [spaces.lexical])
    3. SPECTER2 embedding graph       (cosine similarity, [spaces.semantic])
    4. Fine-tuned embedding graph     (cosine similarity, [spaces.finetuned])

Mirrors the original two-column (Original vs. Fine-tuned) summary table, adding
the coupling and TF-IDF graphs as further columns. (Filename kept for history;
it compares up to four graphs.)

Inputs come from comparison.load: every enabled, built space's array and the
coupling matrix, each proven against the index's paper_ids.  A diverged or
unrecorded one is refused non-zero before any graph is built; a disabled or
unbuilt space, or an unbuilt coupling matrix, drops its column and the reason
is printed and written into the txt and tex outputs.

Row semantics
-------------
"Complete graph" rows (mean/std cosine similarity, silhouette, Davies-Bouldin
over Louvain communities of the *complete* similarity graph) require a cosine
vector space, so they are N/A ("--") for the coupling graph.

"Thresholded graph" rows are structural and apply to every column:
  - each space's graph is thresholded at its own [spaces.<name>].threshold
    (--sim-threshold overrides semantic and fine-tuned, --tfidf-threshold
    lexical; the TF-IDF scale is never mixed with SPECTER2's)
  - the coupling graph is thresholded at >= --coupling-min shared references
Silhouette / Davies-Bouldin of the thresholded-graph Louvain communities are
scored in each graph's embedding space; the coupling communities are scored in
the semantic (SPECTER2) space — the coupling graph has no space of its own.
The "Scored in" row names the space of every column.

Default outputs go under [corpus].output_dir; an explicit flag is used as given.

Usage:
    uv run python3 scripts/compare_three_graphs.py
    uv run python3 scripts/compare_three_graphs.py --sim-threshold 0.94 --coupling-min 2
    uv run python3 scripts/compare_three_graphs.py --config corpus.toml
"""
import argparse
from collections import Counter

import numpy as np
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity as nx_modularity
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

import comparison
from corpus_network import corpus_config

NA = comparison.NA


# ────────────────────────── graph builders ──────────────────────────
def sim_graph(embeddings, threshold, n_nodes):
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(n_nodes, k=1)
    sims = sim[iu, ju]
    mask = sims >= threshold
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(
        zip(iu[mask].tolist(), ju[mask].tolist(), sims[mask].astype(float).tolist())
    )
    return G


def coupling_graph(matrix, min_shared, n_nodes):
    coo = matrix.tocoo()
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    for i, j, s in zip(coo.row, coo.col, coo.data):
        if i < j and s >= min_shared:
            G.add_edge(int(i), int(j), weight=float(s))
    return G


# ────────────────────────── metrics ──────────────────────────
def louvain_labels(G, resolution, seed):
    """Return (label_array, communities, modularity). Edgeless -> all singletons."""
    n = G.number_of_nodes()
    if G.number_of_edges() == 0:
        return np.arange(n), [{i} for i in range(n)], float("nan")
    comms = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    comms = sorted(comms, key=len, reverse=True)
    labels = np.full(n, -1, dtype=np.int64)
    for cid, comm in enumerate(comms):
        for node in comm:
            labels[node] = cid
    mod = float(nx_modularity(G, comms, weight="weight", resolution=resolution))
    return labels, comms, mod


def embedding_quality(embeddings, labels):
    """Silhouette (cosine) & Davies-Bouldin on `embeddings`, keeping only nodes
    whose community has >= 2 members."""
    counts = Counter(labels.tolist())
    keep = {lbl for lbl, c in counts.items() if c >= 2}
    mask = np.array([lbl in keep for lbl in labels])
    if mask.sum() < 2 or len(set(labels[mask].tolist())) < 2:
        return float("nan"), float("nan")
    X, y = embeddings[mask], labels[mask]
    return (float(silhouette_score(X, y, metric="cosine")),
            float(davies_bouldin_score(X, y)))


def structural(G):
    n = G.number_of_nodes()
    comps = list(nx.connected_components(G))
    lcc = max((len(c) for c in comps), default=0)
    return {
        "edges": G.number_of_edges(),
        "isolated": int(sum(1 for _, d in G.degree() if d == 0)),
        "components": len(comps),
        "lcc": lcc,
    }


def column_for_sim(name, embeddings, sim_threshold, resolution, seed):
    """Full metric column for an embedding-based graph."""
    n = embeddings.shape[0]
    print(f"  [{name}] complete-graph similarity stats + Louvain…")
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(n, k=1)
    sims_all = sim[iu, ju]

    # Complete (all-pairs) graph -> Louvain -> embedding quality
    Gc = sim_graph(embeddings, threshold=-1.0, n_nodes=n)   # all pairs (cosine>0 here)
    lab_c, _, _ = louvain_labels(Gc, resolution, seed)
    sil_c, db_c = embedding_quality(embeddings, lab_c)

    # Thresholded graph
    print(f"  [{name}] thresholded graph (>= {sim_threshold}) + Louvain…")
    Gt = sim_graph(embeddings, threshold=sim_threshold, n_nodes=n)
    st = structural(Gt)
    lab_t, _, mod_t = louvain_labels(Gt, resolution, seed)
    sil_t, db_t = embedding_quality(embeddings, lab_t)

    return {
        "sim_mean": sims_all.mean(),
        "sim_std":  sims_all.std(),
        "sil_complete": sil_c,
        "db_complete":  db_c,
        "edges": st["edges"],
        "isolated": st["isolated"],
        "components": st["components"],
        "lcc": st["lcc"],
        "modularity": mod_t,
        "sil_thr": sil_t,
        "db_thr":  db_t,
    }


def column_for_coupling(matrix, min_shared, score_embeddings, resolution, seed, n_nodes):
    """Metric column for the coupling graph; quality scored in `score_embeddings`
    (None when the scoring space is absent: silhouette / Davies-Bouldin are NA)."""
    n = n_nodes   # every paper of the index is a node
    print(f"  [coupling] thresholded graph (>= {min_shared} shared refs) + Louvain…")
    G = coupling_graph(matrix, min_shared, n_nodes=n)
    st = structural(G)
    lab, _, mod = louvain_labels(G, resolution, seed)
    if score_embeddings is None:
        sil, db = float("nan"), float("nan")
    else:
        sil, db = embedding_quality(score_embeddings, lab)
    return {
        "sim_mean": NA,
        "sim_std":  NA,
        "sil_complete": NA,
        "db_complete":  NA,
        "edges": st["edges"],
        "isolated": st["isolated"],
        "components": st["components"],
        "lcc": st["lcc"],
        "modularity": mod,
        "sil_thr": sil,
        "db_thr":  db,
    }


# ────────────────────────── rendering ──────────────────────────
# (row key, human label, kind)  kind: f4=4-decimal float, int=integer
ROWS = [
    ("sim_mean",     "Mean similarity (complete graph)",        "f4"),
    ("sim_std",      "Similarity std. dev. (complete graph)",   "f4"),
    ("sil_complete", "Silhouette (complete graph)",             "f4"),
    ("db_complete",  "Davies--Bouldin (complete graph)",        "f4"),
    ("edges",        "Edges (thresholded)",                     "int"),
    ("isolated",     "Isolated nodes (thresholded)",            "int"),
    ("components",   "Connected components (thresholded)",      "int"),
    ("lcc",          "Largest connected component (thresholded)","int"),
    ("modularity",   "Modularity (thresholded)",                "f4"),
    ("sil_thr",      "Silhouette (thresholded)",                "f4"),
    ("db_thr",       "Davies--Bouldin (thresholded)",           "f4"),
]
SCORED_IN = "Scored in"


def fmt(value, kind):
    if isinstance(value, str):           # NA marker
        return value
    if isinstance(value, float) and np.isnan(value):
        return NA
    return f"{value:.4f}" if kind == "f4" else f"{int(value)}"


def threshold_phrases(loaded, thresholds, coupling_min, *, tex=False):
    """One phrase per present column, saying the cut its graph was built at."""
    geq = r"$\geq$" if tex else ">="
    out = []
    for c in loaded.columns:
        if c == comparison.COUPLING:
            out.append(f"coupling at {geq} {coupling_min} shared references")
        else:
            out.append(f"{comparison.label(c)} ({c}) at cosine similarity "
                       f"{geq} {thresholds[c]}")
    return out


def render_text(data, loaded, thresholds, coupling_min):
    W = 12
    cols = loaded.columns
    head = f"{'Metric':42s}" + "".join(f"{comparison.label(c):>{W}s}" for c in cols)
    lines = [head, "-" * len(head)]
    for key, label, kind in ROWS:
        cells = "".join(f"{fmt(data[c][key], kind):>{W}s}" for c in cols)
        lines.append(f"{label.replace('--','–'):42s}{cells}")
    lines.append(f"{SCORED_IN:42s}" + "".join(f"{s:>{W}s}" for s in loaded.scored_in_row()))
    lines += ["",
              "Thresholds (per space): "
              + "; ".join(threshold_phrases(loaded, thresholds, coupling_min)) + "."]
    if comparison.COUPLING in cols:
        scored = ("; it is scored in the semantic space"
                  if loaded.scored_in(comparison.COUPLING) else "")
        lines.append("'--' = not applicable (coupling graph has no cosine-similarity "
                     f"space{scored}).")
    lines += loaded.notes()
    return "\n".join(lines)


def render_latex(data, loaded, thresholds, coupling_min):
    cols = loaded.columns
    colspec = "l" + "r" * len(cols)
    header = "Metric & " + " & ".join(comparison.label(c) for c in cols) + r" \\"
    caption = (r"Structural and clustering-quality comparison of the "
               + ", ".join(f"{comparison.label(c)}" for c in cols) + " graphs. "
               + "Each graph is cut at its own threshold: "
               + "; ".join(threshold_phrases(loaded, thresholds, coupling_min, tex=True))
               + ". ")
    if comparison.COUPLING in cols:
        caption += (r"`Complete graph' rows require a cosine vector space and are not "
                    r"applicable to the coupling graph. ")
    caption += (r"Silhouette and Davies--Bouldin score each graph's Louvain communities "
                r"in the space named in the `Scored in' row"
                + (r" (the coupling communities in the semantic space)"
                   if loaded.scored_in(comparison.COUPLING) else "") + ". ")
    caption += " ".join(comparison.tex_escape(n) + "." for n in loaded.notes())
    out = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption.rstrip() + "}",
        r"\label{tab:graph-comparison}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\hline",
        header,
        r"\hline",
    ]
    for key, label, kind in ROWS:
        cells = [fmt(data[c][key], kind) for c in cols]
        cells = [c if c != NA else r"\textemdash" for c in cells]
        body = " & ".join(f"{c:>12s}" for c in cells)
        out.append(f"{label:42s} & {body} \\\\")
    cells = [s if s != NA else r"\textemdash" for s in loaded.scored_in_row()]
    out.append(r"\hline")
    out.append(f"{SCORED_IN:42s} & " + " & ".join(f"{c:>12s}" for c in cells) + r" \\")
    out += [r"\hline", r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def render_png(data, loaded, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = loaded.columns
    cell_text, row_labels = [], []
    for key, label, kind in ROWS:
        row_labels.append(label.replace("--", "–"))
        cell_text.append([fmt(data[c][key], kind).replace(NA, "—") for c in cols])
    row_labels.append(SCORED_IN)
    cell_text.append([s.replace(NA, "—") for s in loaded.scored_in_row()])

    fig, ax = plt.subplots(figsize=(2.1 * len(cols) + 0.1, 0.45 * len(row_labels) + 0.6))
    ax.axis("off")
    tbl = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=[comparison.label(c) for c in cols],
        cellLoc="center", rowLoc="left", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1, 1.4)
    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("none")
        if r == 0:                       # header row
            cell.set_text_props(fontweight="bold")
            cell.visible_edges = "B"
        if c == -1:                      # row-label column
            cell.set_text_props(ha="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    ap.add_argument("--sim-threshold", type=float, default=None,
                    help="cosine threshold for the semantic and fine-tuned graphs "
                         "(default: each space's [spaces.<name>].threshold)")
    ap.add_argument("--tfidf-threshold", type=float, default=None,
                    help="cosine threshold for the lexical (TF-IDF) graph (default: "
                         "[spaces.lexical].threshold; TF-IDF cosines are much "
                         "smaller than SPECTER2's)")
    ap.add_argument("--coupling-min", type=int, default=2)
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tex", default=None,
                    help="default: three_graph_comparison.tex under [corpus].output_dir")
    ap.add_argument("--txt", default=None,
                    help="default: three_graph_comparison.txt under [corpus].output_dir")
    ap.add_argument("--png", default=None,
                    help="default: three_graph_comparison.png under [corpus].output_dir")
    args = ap.parse_args()
    cfg = corpus_config.load_or_exit()

    print("Loading the spaces & coupling matrix…")
    loaded = comparison.load(cfg)
    overrides = {"semantic": args.sim_threshold, "finetuned": args.sim_threshold,
                 "lexical": args.tfidf_threshold}
    thresholds = {s: comparison.threshold(cfg, s, overrides[s]) for s in loaded.spaces}

    print("Computing columns…")
    data = {}
    for c in loaded.columns:
        if c == comparison.COUPLING:
            data[c] = column_for_coupling(loaded.coupling, args.coupling_min,
                                          loaded.scoring(c), args.resolution,
                                          args.seed, loaded.n)
        else:
            data[c] = column_for_sim(comparison.label(c), loaded.spaces[c],
                                     thresholds[c], args.resolution, args.seed)

    text = render_text(data, loaded, thresholds, args.coupling_min)
    print("\n" + text + "\n")

    txt = comparison.ensure_parent(
        comparison.output_path(cfg, args.txt, "three_graph_comparison.txt"))
    tex = comparison.ensure_parent(
        comparison.output_path(cfg, args.tex, "three_graph_comparison.tex"))
    png = comparison.ensure_parent(
        comparison.output_path(cfg, args.png, "three_graph_comparison.png"))
    with open(txt, "w") as f:
        f.write(text + "\n")
    print(f"Wrote {txt}")
    with open(tex, "w") as f:
        f.write(render_latex(data, loaded, thresholds, args.coupling_min) + "\n")
    print(f"Wrote {tex}")
    render_png(data, loaded, png)


if __name__ == "__main__":
    main()
