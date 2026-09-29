"""
Fixed-density comparison of the four paper graphs.

For each method —
    Coupling   (shared-reference counts from OpenAlex)
    TF-IDF     (cosine similarity, bag-of-words TF-IDF)
    SPECTER2   (cosine similarity, original embeddings)
    Fine-tuned (cosine similarity, LoRA-tuned embeddings)
— a graph is built with the SAME number of edges by keeping the top-weighted
edges globally, at several target densities (default 1, 2, 5, 10 %).

This isolates the effect of edge weighting from the effect of graph density:
it answers "are the fine-tuned gains still present when every method has the
same number of edges?", which the single-threshold table cannot.

For each (method, density) we report:
    target / actual edges, isolated nodes, connected components,
    largest connected component, Louvain modularity, silhouette,
    Davies--Bouldin.

Silhouette / Davies--Bouldin score each graph's Louvain communities in a cosine
vector space: each embedding graph in its own space, the coupling graph in the
semantic (SPECTER2) space (it has no space of its own).  Every output names
the space each column is scored in (csv `scored_in`, a "Scored in" row in txt
and tex, the png legend).

Inputs come from comparison.load: every enabled, built space and the coupling
matrix, each proven against the index's paper_ids (so node i is the same paper
in every graph).  A diverged or unrecorded one is refused non-zero before any
graph is built; a disabled or unbuilt space, or an unbuilt coupling matrix,
drops its column with the reason printed and written into the txt and tex.

Outputs: fixed_density_comparison.csv / .txt / .tex / .png, by default under
[corpus].output_dir.

Usage:
    uv run python3 scripts/compare_fixed_density.py
    uv run python3 scripts/compare_fixed_density.py --densities 0.01 0.02 0.05 0.10
    uv run python3 scripts/compare_fixed_density.py --config corpus.toml
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity as nx_modularity
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

import comparison
from corpus_network import corpus_config

NA = comparison.NA


# ────────────────── ranked edge lists (computed once per method) ──────────────────
def ranked_sim_edges(embeddings, n_nodes):
    """Upper-triangle (i<j) cosine-similarity edges, sorted by weight descending.
    Returns (rows, cols, weights) as parallel arrays."""
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(n_nodes, k=1)
    w = sim[iu, ju]
    order = np.argsort(w)[::-1]           # descending
    return iu[order], ju[order], w[order]


def ranked_coupling_edges(matrix):
    """Upper-triangle (i<j) coupling edges, sorted by shared-reference count
    descending. Returns (rows, cols, weights)."""
    coo = matrix.tocoo()
    keep = coo.row < coo.col
    r, c, w = coo.row[keep], coo.col[keep], coo.data[keep].astype(np.float64)
    order = np.argsort(w, kind="stable")[::-1]   # descending; stable for tie reproducibility
    return r[order], c[order], w[order]


def top_k_graph(rows, cols, weights, k, n_nodes):
    """Graph on n_nodes keeping the k top-weighted edges (or all, if fewer)."""
    k = min(k, len(weights))
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(
        zip(rows[:k].tolist(), cols[:k].tolist(), weights[:k].astype(float).tolist())
    )
    return G


# ────────────────────────── metrics ──────────────────────────
def louvain_labels(G, resolution, seed):
    """(label_array, communities, modularity). Edgeless -> all singletons."""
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
    comps = list(nx.connected_components(G))
    return {
        "edges": G.number_of_edges(),
        "isolated": int(sum(1 for _, d in G.degree() if d == 0)),
        "components": len(comps),
        "lcc": max((len(c) for c in comps), default=0),
        "num_communities": 0,   # filled by caller
    }


def metrics_for_graph(G, score_embeddings, resolution, seed, target_edges):
    """`score_embeddings` None (scoring space absent): silhouette / DB are NaN."""
    st = structural(G)
    lab, comms, mod = louvain_labels(G, resolution, seed)
    if score_embeddings is None:
        sil, db = float("nan"), float("nan")
    else:
        sil, db = embedding_quality(score_embeddings, lab)
    nontrivial = sum(1 for c in comms if len(c) >= 2)
    return {
        "target_edges": int(target_edges),
        "edges": st["edges"],
        "isolated": st["isolated"],
        "components": st["components"],
        "lcc": st["lcc"],
        "num_communities": nontrivial,
        "modularity": mod,
        "silhouette": sil,
        "davies_bouldin": db,
    }


# ────────────────────────── rendering ──────────────────────────
ROWS = [
    ("target_edges",    "Target edges",                 "int"),
    ("edges",           "Actual edges",                 "int"),
    ("isolated",        "Isolated nodes",               "int"),
    ("components",      "Connected components",         "int"),
    ("lcc",             "Largest connected component",  "int"),
    ("num_communities", "Louvain communities (>=2)",    "int"),
    ("modularity",      "Modularity",                   "f4"),
    ("silhouette",      "Silhouette",                   "f4"),
    ("davies_bouldin",  "Davies--Bouldin",              "f4"),
]
SCORED_IN = "Scored in"


def fmt(value, kind):
    if isinstance(value, str):
        return value
    if isinstance(value, float) and np.isnan(value):
        return NA
    return f"{value:.4f}" if kind == "f4" else f"{int(value)}"


def render_text(per_density, n, max_edges, loaded):
    W = 12
    cols = loaded.columns
    out = [f"Fixed-density graph comparison  (n = {n} papers, "
           f"max possible edges = {max_edges})",
           "Top-weighted edges kept globally per method at each target density.",
           ""]
    for d, data in per_density:
        out.append(f"=== Density {d:.0%}  (target {int(round(d*max_edges))} edges) ===")
        head = f"{'Metric':30s}" + "".join(f"{comparison.label(c):>{W}s}" for c in cols)
        out.append(head)
        out.append("-" * len(head))
        for key, label, kind in ROWS:
            cells = "".join(f"{fmt(data[c][key], kind):>{W}s}" for c in cols)
            out.append(f"{label.replace('--','–'):30s}{cells}")
        out.append(f"{SCORED_IN:30s}" + "".join(f"{s:>{W}s}" for s in loaded.scored_in_row()))
        out.append("")
    out += [
        "Notes:",
        "  • Edges are the globally top-weighted pairs (cosine similarity for the",
        "    embedding methods, shared-reference count for coupling).",
        "  • 'Actual edges' < 'Target edges' means the method ran out of non-zero",
        "    edges (the coupling graph has a finite number of shared-reference pairs).",
        "  • Silhouette / Davies–Bouldin score each method's Louvain communities in",
        "    the cosine space named in the 'Scored in' row: each embedding graph in its",
        "    own space, coupling in the semantic space (it has no space of its own).",
    ]
    out += [f"  • {note}" for note in loaded.notes()]
    return "\n".join(out)


def render_latex(per_density, n, max_edges, loaded):
    cols = loaded.columns
    colspec = "l" + "r" * len(cols)
    notes = " ".join(comparison.tex_escape(note) + "." for note in loaded.notes())
    scored = [s if s != NA else r"\textemdash" for s in loaded.scored_in_row()]
    out = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Fixed-density comparison of the "
        + ", ".join(comparison.label(c) for c in cols) + " graphs. "
        r"At each target density the top-weighted "
        r"edges are kept globally, so every graph has the same number of edges "
        r"(up to the coupling graph's finite edge budget). Silhouette and "
        r"Davies--Bouldin score each graph's Louvain communities in the cosine "
        r"space named in the `Scored in' row (coupling in the semantic space). "
        rf"$n={n}$ papers, maximum ${max_edges}$ possible edges."
        + (" " + notes if notes else "") + "}",
        r"\label{tab:fixed-density}",
        rf"\begin{{tabular}}{{{colspec}}}",
        r"\hline",
        "Metric & " + " & ".join(comparison.label(c) for c in cols) + r" \\",
        r"\hline",
        f"{SCORED_IN:30s} & "
        + " & ".join(f"{s:>12s}" for s in scored) + r" \\",
        r"\hline",
    ]
    for d, data in per_density:
        out.append(r"\multicolumn{%d}{l}{\emph{Density %.0f\%% "
                   r"(target %d edges)}} \\" % (len(cols) + 1, d * 100,
                                                round(d * max_edges)))
        out.append(r"\hline")
        for key, label, kind in ROWS:
            cells = [fmt(data[c][key], kind) for c in cols]
            cells = [c if c != NA else r"\textemdash" for c in cells]
            body = " & ".join(f"{c:>12s}" for c in cells)
            tex_label = label.replace(">=", r"$\geq$")
            out.append(f"{tex_label:30s} & {body} \\\\")
        out.append(r"\hline")
    out += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(out)


def render_csv(per_density, max_edges, path, loaded):
    recs = []
    for d, data in per_density:
        for c in loaded.columns:
            rec = {"method": comparison.label(c),
                   "scored_in": loaded.scored_in(c) or "",
                   "density": d,
                   "target_edges": int(round(d * max_edges))}
            rec.update({k: data[c][k] for k, _, _ in ROWS})
            recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_csv(path, index=False)
    print(f"Wrote {path}")
    return df


def render_png(per_density, max_edges, path, loaded):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    densities = [d for d, _ in per_density]
    x = [d * 100 for d in densities]
    panels = [("modularity", "Louvain modularity"),
              ("silhouette", "Silhouette (cosine)"),
              ("davies_bouldin", "Davies–Bouldin")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (key, title) in zip(axes, panels):
        for c in loaded.columns:
            y = [per_density[i][1][c][key] for i in range(len(densities))]
            ax.plot(x, y, "-o", label=loaded.legend_label(c),
                    color=comparison.COLORS[c], markersize=5, linewidth=2)
        ax.set_xlabel("target density (%)", fontsize=14)
        ax.set_ylabel(title, fontsize=14)
        ax.set_title(title, fontsize=15)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=12)
    axes[0].legend(fontsize=11)
    fig.suptitle("Fixed-density graph comparison", fontsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    ap.add_argument("--densities", type=float, nargs="+",
                    default=[0.01, 0.02, 0.05, 0.10])
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    for ext in ("csv", "txt", "tex", "png"):
        ap.add_argument(f"--{ext}", default=None,
                        help=f"default: fixed_density_comparison.{ext} under "
                             "[corpus].output_dir")
    args = ap.parse_args()
    cfg = corpus_config.load_or_exit()

    print("Loading the spaces & coupling matrix…")
    loaded = comparison.load(cfg)
    n = loaded.n
    max_edges = n * (n - 1) // 2
    print(f"  n = {n}, max possible edges = {max_edges}")

    print("Ranking edges per method (once)…")
    ranked = {}
    for c in loaded.columns:
        if c == comparison.COUPLING:
            edges = ranked_coupling_edges(loaded.coupling)
        else:
            edges = ranked_sim_edges(loaded.spaces[c], n)
        ranked[c] = (edges, loaded.scoring(c))
        w = edges[2]
        top = f"max weight {w.max():.4g}" if len(w) else "none"
        print(f"  [{c}] {len(w)} candidate edges ({top})")

    per_density = []
    for d in sorted(args.densities):
        k = int(round(d * max_edges))
        print(f"\nDensity {d:.0%}  → top {k} edges")
        data = {}
        for c in loaded.columns:
            (rows, cols, w), space = ranked[c]
            G = top_k_graph(rows, cols, w, k, n)
            data[c] = metrics_for_graph(G, space, args.resolution, args.seed, k)
            cap = "  (CAPPED: ran out of edges)" if data[c]["edges"] < k else ""
            print(f"  [{comparison.label(c):10s}] edges={data[c]['edges']:6d}  "
                  f"comp={data[c]['components']:4d}  lcc={data[c]['lcc']:4d}  "
                  f"Q={data[c]['modularity']:.4f}  sil={data[c]['silhouette']:.4f}  "
                  f"DB={data[c]['davies_bouldin']:.4f}{cap}")
        per_density.append((d, data))

    text = render_text(per_density, n, max_edges, loaded)
    print("\n" + text + "\n")
    out = {ext: comparison.ensure_parent(comparison.output_path(
        cfg, getattr(args, ext), f"fixed_density_comparison.{ext}"))
        for ext in ("csv", "txt", "tex", "png")}
    with open(out["txt"], "w") as f:
        f.write(text + "\n")
    print(f"Wrote {out['txt']}")
    with open(out["tex"], "w") as f:
        f.write(render_latex(per_density, n, max_edges, loaded) + "\n")
    print(f"Wrote {out['tex']}")
    render_csv(per_density, max_edges, out["csv"], loaded)
    render_png(per_density, max_edges, out["png"], loaded)


if __name__ == "__main__":
    main()
