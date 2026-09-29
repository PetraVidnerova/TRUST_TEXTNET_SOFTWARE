"""
Threshold sweep within each method — supporting experiment.

For each method present (Coupling / TF-IDF / SPECTER2 / Fine-tuned) we retain
the top P% of that method's *own* ranked edge pool, for P in {0.5, 1, 2, 5, 10}.
Because the x-axis is a percentile of each method's similarity distribution
(not a raw threshold value), the comparison is scale-free.

Inputs come from comparison.load: every enabled, built space and the coupling
matrix, each proven against the index's paper_ids.  A diverged or unrecorded
one is refused non-zero before any graph is built; a disabled or unbuilt space,
or an unbuilt coupling matrix, drops its curve with the reason printed.
Silhouette / Davies-Bouldin score each method's communities in its own space,
the coupling graph's in the semantic space; the csv's `scored_in` column and
every plot legend name that space.

Four plots are produced, each with one curve per method:
  • modularity_sweep.png      — Louvain modularity vs. retained-edge percentile
  • lcc_sweep.png             — LCC size vs. retained-edge percentile
  • silhouette_sweep.png      — Silhouette (cosine) vs. retained-edge percentile
  • davies_bouldin_sweep.png  — Davies–Bouldin vs. retained-edge percentile

One combined 4-panel figure is also written: threshold_sweep.png

A CSV summary is written to threshold_sweep.csv.  Every default output path
lies under [corpus].output_dir; an explicit --csv / --out-prefix is used as
given.

Usage:
    uv run python3 scripts/threshold_sweep.py
    uv run python3 scripts/threshold_sweep.py --percentiles 0.5 1 2 5 10 20
    uv run python3 scripts/threshold_sweep.py --config corpus.toml
"""
import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity as nx_modularity
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

import comparison
from corpus_network import corpus_config


# ─────────────────────── edge ranking ───────────────────────

def ranked_sim_edges(embeddings):
    """Upper-triangle cosine-similarity edges, sorted descending.
    Returns (rows, cols, weights) as parallel numpy arrays."""
    n = embeddings.shape[0]
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(n, k=1)
    w = sim[iu, ju]
    order = np.argsort(w)[::-1]
    return iu[order], ju[order], w[order]


def ranked_coupling_edges(matrix):
    """Upper-triangle coupling edges, sorted descending."""
    coo = matrix.tocoo()
    keep = coo.row < coo.col
    r, c, w = coo.row[keep], coo.col[keep], coo.data[keep].astype(np.float64)
    order = np.argsort(w, kind="stable")[::-1]
    return r[order], c[order], w[order]


def top_k_graph(rows, cols, weights, k, n_nodes):
    k = min(k, len(weights))
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(
        zip(rows[:k].tolist(), cols[:k].tolist(), weights[:k].astype(float).tolist())
    )
    return G


# ─────────────────────── metrics ────────────────────────────

def louvain_labels(G, resolution, seed):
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
    """Silhouette (cosine) & Davies–Bouldin, excluding singleton communities."""
    counts = Counter(labels.tolist())
    keep = {lbl for lbl, c in counts.items() if c >= 2}
    mask = np.array([lbl in keep for lbl in labels])
    if mask.sum() < 2 or len(set(labels[mask].tolist())) < 2:
        return float("nan"), float("nan")
    X, y = embeddings[mask], labels[mask]
    return (float(silhouette_score(X, y, metric="cosine")),
            float(davies_bouldin_score(X, y)))


def lcc_size(G):
    comps = list(nx.connected_components(G))
    return max((len(c) for c in comps), default=0)


def compute_metrics(G, score_embeddings, resolution, seed):
    """`score_embeddings` None (scoring space absent): silhouette / DB are NaN."""
    lab, comms, mod = louvain_labels(G, resolution, seed)
    if score_embeddings is None:
        sil, db = float("nan"), float("nan")
    else:
        sil, db = embedding_quality(score_embeddings, lab)
    return {
        "modularity": mod,
        "lcc": lcc_size(G),
        "silhouette": sil,
        "davies_bouldin": db,
        "edges": G.number_of_edges(),
    }


# ─────────────────────── sweep ───────────────────────────────

def sweep_method(rows, cols, weights, score_embeddings, n_nodes,
                 percentiles, resolution, seed, label):
    total = len(weights)
    print(f"  [{label}] {total} candidate edges")
    records = []
    for pct in percentiles:
        k = max(1, int(round(pct / 100.0 * total)))
        G = top_k_graph(rows, cols, weights, k, n_nodes)
        m = compute_metrics(G, score_embeddings, resolution, seed)
        m["percentile"] = pct
        m["k"] = k
        records.append(m)
        print(f"      {pct:5.1f}%  → k={k:6d}  "
              f"Q={m['modularity']:.4f}  lcc={m['lcc']:4d}  "
              f"sil={m['silhouette']:.4f}  db={m['davies_bouldin']:.4f}")
    return records


# ─────────────────────── plotting ────────────────────────────

def make_plots(results, percentiles, n_nodes, out_prefix, loaded, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("modularity",      "Louvain modularity",    None),
        ("lcc",             f"LCC size (of {n_nodes})", None),
        ("silhouette",      "Silhouette (cosine)",   None),
        ("davies_bouldin",  "Davies–Bouldin",        None),
    ]

    # Combined 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for ax, (key, ylabel, ylim) in zip(axes, panels):
        for c in loaded.columns:
            y = [r[key] for r in results[c]]
            ax.plot(percentiles, y, "-o", label=loaded.legend_label(c),
                    color=comparison.COLORS[c], markersize=6, linewidth=2)
        ax.set_xlabel("retained-edge percentile (%)", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_title(ylabel, fontsize=14)
        ax.set_xscale("log")
        ax.set_xticks(percentiles)
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%")
        )
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=11)
        if ylim:
            ax.set_ylim(*ylim)
    axes[0].legend(fontsize=11)
    fig.suptitle("Threshold sweep — within each method\n"
                 "(x-axis = percentile of method's own edge distribution)",
                 fontsize=14)
    fig.tight_layout()
    combined_path = comparison.ensure_parent(f"{out_prefix}.png")
    fig.savefig(combined_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {combined_path}")

    # Individual plots
    for key, ylabel, ylim in panels:
        fig, ax = plt.subplots(figsize=(8, 5))
        for c in loaded.columns:
            y = [r[key] for r in results[c]]
            ax.plot(percentiles, y, "-o", label=loaded.legend_label(c),
                    color=comparison.COLORS[c], markersize=6, linewidth=2)
        ax.set_xlabel("retained-edge percentile (%)", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(f"{ylabel} vs. retained-edge percentile", fontsize=14)
        ax.set_xscale("log")
        ax.set_xticks(percentiles)
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%")
        )
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="both", labelsize=12)
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=12)
        fig.tight_layout()
        out = comparison.ensure_parent(
            os.path.join(os.path.dirname(out_prefix), f"{key}_sweep.png"))
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}")


# ─────────────────────── main ────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    ap.add_argument("--percentiles", type=float, nargs="+",
                    default=[0.5, 1.0, 2.0, 5.0, 10.0],
                    metavar="P",
                    help="Edge percentiles to evaluate (default: 0.5 1 2 5 10)")
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--csv", default=None,
                    help="default: threshold_sweep.csv under [corpus].output_dir")
    ap.add_argument("--out-prefix", default=None,
                    help="combined figure is <prefix>.png (default: "
                         "threshold_sweep under [corpus].output_dir)")
    args = ap.parse_args()
    cfg = corpus_config.load_or_exit()

    percentiles = sorted(args.percentiles)

    print("Loading the spaces & coupling matrix…")
    loaded = comparison.load(cfg)
    n = loaded.n
    print(f"  n = {n} papers")

    print("Ranking edges per method (once)…")
    ranked = {}
    for c in loaded.columns:
        if c == comparison.COUPLING:
            edges = ranked_coupling_edges(loaded.coupling)
        else:
            edges = ranked_sim_edges(loaded.spaces[c])
        ranked[c] = (edges, loaded.scoring(c))

    results = {}
    for c in loaded.columns:
        mlabel = comparison.label(c)
        print(f"\nSweeping {mlabel}…")
        (rows, cols, weights), score_emb = ranked[c]
        results[c] = sweep_method(
            rows, cols, weights, score_emb, n,
            percentiles, args.resolution, args.seed, mlabel
        )

    # CSV
    rows_csv = []
    for c in loaded.columns:
        for rec in results[c]:
            rows_csv.append({
                "method": comparison.label(c),
                "scored_in": loaded.scored_in(c) or "",
                "percentile": rec["percentile"],
                "k_edges": rec["k"],
                "actual_edges": rec["edges"],
                "lcc": rec["lcc"],
                "modularity": rec["modularity"],
                "silhouette": rec["silhouette"],
                "davies_bouldin": rec["davies_bouldin"],
            })
    csv_path = comparison.ensure_parent(
        comparison.output_path(cfg, args.csv, "threshold_sweep.csv"))
    df = pd.DataFrame(rows_csv)
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    print("\nBuilding plots…")
    out_prefix = comparison.output_path(cfg, args.out_prefix, "threshold_sweep")
    make_plots(results, percentiles, n, out_prefix, loaded, cfg)
    for line in loaded.notes():
        print(f"Note: {line}")


if __name__ == "__main__":
    main()
