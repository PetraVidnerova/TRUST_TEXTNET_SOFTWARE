"""
Compare community structure of the similarity graphs of two representation
spaces, A and B (--spaces A B; default: semantic finetuned, i.e. SPECTER2 vs.
its coupling-fine-tuned variant).

The pair comes from comparison.load_pair, both arrays proven against the
index's paper_ids; a member that is disabled, unbuilt, diverged or unrecorded
is refused non-zero before any graph is built.  Each graph is cut at its own
[spaces.<name>].threshold (--threshold overrides the semantic and fine-tuned
cut, --tfidf-threshold the lexical one).  Each side's silhouette and
Davies-Bouldin are scored in that side's own space, named in the scored_in row.

Self-contained: runs Louvain on both thresholded graphs, then reports
  - per-graph: #communities, singleton count, size of largest, modularity
  - cross-graph: Normalized Mutual Information, Adjusted Rand Index
  - embedding-quality (each embedding space using its own Louvain labels,
    singletons dropped): silhouette (cosine), Davies-Bouldin

Usage:
    uv run python3 scripts/compare_communities.py                     # configured thresholds
    uv run python3 scripts/compare_communities.py --threshold 0.9
    uv run python3 scripts/compare_communities.py --spaces semantic lexical
    uv run python3 scripts/compare_communities.py --resolution 1.5    # Louvain resolution
    uv run python3 scripts/compare_communities.py --csv comm.csv
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
    davies_bouldin_score,
)
from sklearn.metrics.pairwise import cosine_similarity

import comparison
from corpus_network import corpus_config


def build_graph(embeddings: np.ndarray, threshold: float) -> nx.Graph:
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(len(embeddings), k=1)
    sims = sim[iu, ju]
    mask = sims >= threshold
    G = nx.Graph()
    G.add_nodes_from(range(len(embeddings)))
    G.add_weighted_edges_from(
        zip(iu[mask].tolist(), ju[mask].tolist(), sims[mask].astype(float).tolist())
    )
    return G


def louvain_partition(G: nx.Graph, resolution: float, seed: int):
    """Return (label_array, list_of_communities_as_sets, modularity)."""
    n = G.number_of_nodes()
    if G.number_of_edges() == 0:
        labels = np.arange(n)   # every node its own "community"
        return labels, [{i} for i in range(n)], float("nan")

    communities = louvain_communities(G, weight="weight",
                                      resolution=resolution, seed=seed)
    communities = sorted(communities, key=len, reverse=True)
    labels = np.full(n, -1, dtype=np.int64)
    for cid, comm in enumerate(communities):
        for node in comm:
            labels[node] = cid
    mod = modularity(G, communities, weight="weight", resolution=resolution)
    return labels, communities, mod


def per_graph_summary(name: str, labels: np.ndarray,
                      communities: list, mod: float) -> dict:
    sizes = sorted((len(c) for c in communities), reverse=True)
    singletons = sum(1 for s in sizes if s == 1)
    non_singletons = [s for s in sizes if s > 1]
    return {
        "graph": name,
        "num_communities": len(communities),
        "non_singleton_communities": len(non_singletons),
        "singletons": singletons,
        "largest_community": sizes[0] if sizes else 0,
        "median_nonsingleton_size": int(np.median(non_singletons)) if non_singletons else 0,
        "modularity": mod,
    }


def embedding_quality(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    """Silhouette (cosine) & Davies-Bouldin on embeddings, keeping only
    nodes whose community has ≥2 members."""
    counts = Counter(labels.tolist())
    keep_labels = {lbl for lbl, c in counts.items() if c >= 2}
    mask = np.array([lbl in keep_labels for lbl in labels])
    if mask.sum() < 2 or len({labels[i] for i in np.where(mask)[0]}) < 2:
        return {"silhouette_cosine": float("nan"),
                "davies_bouldin": float("nan"),
                "nodes_scored": int(mask.sum())}
    X = embeddings[mask]
    y = labels[mask]
    sil = float(silhouette_score(X, y, metric="cosine"))
    db  = float(davies_bouldin_score(X, y))
    return {"silhouette_cosine": sil,
            "davies_bouldin": db,
            "nodes_scored": int(mask.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    comparison.add_pair_argument(ap)
    ap.add_argument("--threshold", type=float, default=None,
                    help="cosine-similarity threshold for a semantic or fine-tuned "
                         "graph (default: [spaces.<name>].threshold)")
    ap.add_argument("--tfidf-threshold", type=float, default=None,
                    help="cosine-similarity threshold for the lexical graph "
                         "(default: [spaces.lexical].threshold)")
    ap.add_argument("--resolution", type=float, default=1.0,
                    help="Louvain resolution parameter (default 1.0)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv", type=str, default=None,
                    help="Optional CSV output path for the summary table")
    args = ap.parse_args()
    a, b = comparison.parse_pair(ap, args)
    cfg = corpus_config.load_or_exit()

    print(f"Loading {comparison.pair_title(a, b)}…")
    loaded = comparison.load_pair(cfg, a, b)
    emb = {s: loaded.spaces[s] for s in (a, b)}
    thr = {s: comparison.pair_threshold(cfg, s, args.threshold, args.tfidf_threshold)
           for s in (a, b)}
    la, lb = comparison.label(a), comparison.label(b)
    W = max(len(la), len(lb)) + 1

    graphs = {}
    for s in (a, b):
        print(f"Building the {comparison.label(s)} ({s}) graph at threshold {thr[s]}…")
        graphs[s] = build_graph(emb[s], thr[s])
    for s in (a, b):
        print(f"  {comparison.label(s) + ':':{W}s} {graphs[s].number_of_edges()} edges")

    print(f"Running Louvain (resolution={args.resolution}, seed={args.seed})…")
    parts = {s: louvain_partition(graphs[s], args.resolution, args.seed) for s in (a, b)}

    print("\nComputing silhouette / Davies-Bouldin on embeddings…")
    rows = []
    for s in (a, b):
        labels, comms, mod = parts[s]
        summary = per_graph_summary(comparison.label(s), labels, comms, mod)
        summary.update(embedding_quality(emb[s], labels))
        summary["threshold"] = thr[s]
        summary["scored_in"] = s
        rows.append(summary)

    delta = f"delta ({lb} - {la})"
    df = pd.DataFrame(rows).set_index("graph").T
    df[delta] = pd.to_numeric(df[lb], errors="coerce") \
              - pd.to_numeric(df[la], errors="coerce")

    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    pd.set_option("display.max_rows", None)
    print(f"\n=== Per-graph community structure: {comparison.pair_title(a, b)} ===")
    print(df)

    print("\n=== Cross-graph partition agreement (same nodes, both Louvain) ===")
    nmi = normalized_mutual_info_score(parts[a][0], parts[b][0])
    ari = adjusted_rand_score(parts[a][0], parts[b][0])
    print(f"  NMI (normalized mutual information): {nmi:.4f}")
    print(f"  ARI (adjusted Rand index):           {ari:.4f}")

    # top community size distribution (helps see concentration)
    top_k = 8
    print(f"\n=== Top-{top_k} community sizes ===")
    for s in (a, b):
        sizes = sorted((len(c) for c in parts[s][1]), reverse=True)[:top_k]
        print(f"  {comparison.label(s) + ':':{W}s} {sizes}")

    if args.csv:
        df.to_csv(comparison.ensure_parent(args.csv))
        print(f"\nWrote {args.csv}")


if __name__ == "__main__":
    main()
