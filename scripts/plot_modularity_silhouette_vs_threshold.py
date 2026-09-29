"""
Sweep the cosine-similarity threshold and plot, for the similarity graphs of
two representation spaces:

  - Louvain modularity     vs threshold  →  modularity_vs_threshold.png
                                            (+ modularity_vs_threshold.csv)

The two spaces are A and B (--spaces A B; default: semantic finetuned, i.e.
SPECTER2 vs. its coupling-fine-tuned variant), both arrays proven against the
index's paper_ids by comparison.load_pair; a member that is disabled, unbuilt,
diverged or unrecorded is refused non-zero before anything is computed.  Each
space sweeps its own range — --min/--max for semantic and fine-tuned,
--tfidf-min/--tfidf-max (default 0.02–0.30) for lexical — as
np.linspace(min, max, steps).  When the two ranges differ, B's curve is drawn
at A's x positions and B's thresholds go on a top x-axis.  Columns carry each
space's name; default outputs go under [corpus].output_dir.

Usage:
    uv run python3 scripts/plot_modularity_silhouette_vs_threshold.py
    uv run python3 scripts/plot_modularity_silhouette_vs_threshold.py --min 0.6 --max 0.98 --steps 25
    uv run python3 scripts/plot_modularity_silhouette_vs_threshold.py --spaces semantic lexical
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from networkx.algorithms.community import louvain_communities, modularity as nx_modularity
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

import comparison
from corpus_network import corpus_config


def precompute_sims(embeddings: np.ndarray):
    """Compute upper-triangle similarity vector once; reuse across thresholds."""
    sim = cosine_similarity(embeddings).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    iu, ju = np.triu_indices(len(embeddings), k=1)
    return iu, ju, sim[iu, ju]


def build_graph(iu, ju, sims, threshold, n_nodes):
    mask = sims >= threshold
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_weighted_edges_from(
        zip(iu[mask].tolist(), ju[mask].tolist(), sims[mask].astype(float).tolist())
    )
    return G


def louvain_modularity(G: nx.Graph, resolution: float, seed: int) -> float:
    if G.number_of_edges() == 0:
        return float("nan")
    comms = louvain_communities(G, weight="weight", resolution=resolution, seed=seed)
    return float(nx_modularity(G, comms, weight="weight", resolution=resolution))


def sweep(iu, ju, sims, thresholds, n, resolution, seed, label):
    mods = []
    for t in tqdm(thresholds, desc=f"sweeping {label}"):
        G = build_graph(iu, ju, sims, t, n)
        mods.append(louvain_modularity(G, resolution, seed))
    return np.array(mods)


def plot_curve(loaded, a, b, thresholds, ranges, y_orig, y_ft, ylabel, title,
               out_path, ylim=None):
    """A's curve over A's thresholds; B's at the same x positions, with B's own
    thresholds on a top axis when its range differs."""
    x = thresholds[a]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x, y_orig, "-o", label=f"{comparison.label(a)} ({a})", color=comparison.COLORS[a], markersize=4, linewidth=2)
    ax.plot(x, y_ft,   "-o", label=f"{comparison.label(b)} ({b})", color=comparison.COLORS[b], markersize=4, linewidth=2)
    ax.set_xlabel(comparison.sweep_xlabel(a, ranges[a] != ranges[b]), fontsize=16)
    top = comparison.top_threshold_axis(ax, ranges[a], ranges[b], b, fontsize=16)
    if top is not None:
        top.tick_params(labelsize=14)
    ax.set_ylabel(ylabel, fontsize=16)
    ax.set_title(title, fontsize=16)
    ax.tick_params(axis="both", labelsize=14)
    if ylim is not None:
        ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    comparison.add_pair_argument(ap)
    ap.add_argument("--min", type=float, default=0.6)
    ap.add_argument("--max", type=float, default=0.98)
    ap.add_argument("--tfidf-min", type=float, default=comparison.TFIDF_SWEEP[0],
                    help="lower end of the lexical (TF-IDF) sweep; --min/--max sweep "
                         "the semantic and fine-tuned spaces")
    ap.add_argument("--tfidf-max", type=float, default=comparison.TFIDF_SWEEP[1],
                    help="upper end of the lexical (TF-IDF) sweep")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mod-out", type=str, default=None,
                    help="default: modularity_vs_threshold.png under [corpus].output_dir")
    ap.add_argument("--csv",     type=str, default=None,
                    help="default: modularity_vs_threshold.csv under [corpus].output_dir")
    args = ap.parse_args()
    a, b = comparison.parse_pair(ap, args)
    cfg = corpus_config.load_or_exit()

    print(f"Loading {comparison.pair_title(a, b)}…")
    loaded = comparison.load_pair(cfg, a, b)
    n = loaded.n
    ranges = {s: comparison.sweep_range(s, (args.min, args.max),
                                        (args.tfidf_min, args.tfidf_max))
              for s in (a, b)}
    thresholds = {s: np.linspace(*ranges[s], args.steps) for s in (a, b)}

    print("Precomputing similarities…")
    mod = {}
    for s in (a, b):
        iu, ju, sims = precompute_sims(loaded.spaces[s])
        mod[s] = sweep(iu, ju, sims, thresholds[s], n, args.resolution, args.seed,
                       comparison.label(s))

    out = comparison.ensure_parent(
        comparison.output_path(cfg, args.mod_out, "modularity_vs_threshold.png"))
    plot_curve(loaded, a, b, thresholds, ranges, mod[a], mod[b],
               "Louvain modularity (weighted)",
               f"Modularity vs. threshold  (n = {n} papers)",
               out)

    import pandas as pd
    df = pd.DataFrame({
        f"threshold_{a}":  thresholds[a],
        f"threshold_{b}":  thresholds[b],
        f"modularity_{a}": mod[a],
        f"modularity_{b}": mod[b],
    })
    csv = comparison.ensure_parent(
        comparison.output_path(cfg, args.csv, "modularity_vs_threshold.csv"))
    df.to_csv(csv, index=False)
    print(f"Wrote {csv}")
    print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
