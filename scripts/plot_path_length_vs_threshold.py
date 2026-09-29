"""
Sweep the cosine-similarity threshold and plot average shortest path length
vs threshold for the similarity graphs of two representation spaces.

Path length is computed on the largest connected component (LCC), using
edge distance = 1 - weight (so more-similar papers are "closer").

Because the LCC shrinks as the threshold rises, we also plot the LCC
fraction on a second axis so you can see when the graph falls apart.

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
    uv run python3 scripts/plot_path_length_vs_threshold.py
    uv run python3 scripts/plot_path_length_vs_threshold.py --min 0.6 --max 0.95 --steps 20
    uv run python3 scripts/plot_path_length_vs_threshold.py --unweighted
    uv run python3 scripts/plot_path_length_vs_threshold.py --spaces semantic lexical
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

import comparison
from corpus_network import corpus_config


def upper_tri(embeddings: np.ndarray):
    sim = cosine_similarity(embeddings).astype(np.float32)
    iu, ju = np.triu_indices(len(embeddings), k=1)
    return iu, ju, sim[iu, ju]


def build_graph(iu, ju, sims, threshold, n_nodes):
    mask = sims >= threshold
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    ei, ej, es = iu[mask], ju[mask], sims[mask]
    G.add_weighted_edges_from(zip(ei.tolist(), ej.tolist(), es.astype(float).tolist()))
    return G


def avg_path_length(G: nx.Graph, weighted: bool) -> tuple[float, float]:
    """Return (avg_shortest_path_on_LCC, LCC_fraction_of_nodes)."""
    n = G.number_of_nodes()
    if G.number_of_edges() == 0 or n == 0:
        return float("nan"), 0.0
    lcc_nodes = max(nx.connected_components(G), key=len)
    if len(lcc_nodes) < 2:
        return float("nan"), len(lcc_nodes) / n
    H = G.subgraph(lcc_nodes).copy()
    if weighted:
        for u, v, d in H.edges(data=True):
            d["distance"] = max(1e-6, 1.0 - d["weight"])
        apl = nx.average_shortest_path_length(H, weight="distance")
    else:
        apl = nx.average_shortest_path_length(H)
    return float(apl), len(lcc_nodes) / n


def sweep(iu, ju, sims, thresholds, n_nodes, weighted, label):
    apls, lccs = [], []
    for t in tqdm(thresholds, desc=f"sweeping {label}"):
        G = build_graph(iu, ju, sims, t, n_nodes)
        apl, lcc = avg_path_length(G, weighted)
        apls.append(apl)
        lccs.append(lcc)
    return np.array(apls), np.array(lccs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    comparison.add_pair_argument(ap)
    ap.add_argument("--min", type=float, default=0.6)
    ap.add_argument("--max", type=float, default=0.95)
    ap.add_argument("--tfidf-min", type=float, default=comparison.TFIDF_SWEEP[0],
                    help="lower end of the lexical (TF-IDF) sweep; --min/--max sweep "
                         "the semantic and fine-tuned spaces")
    ap.add_argument("--tfidf-max", type=float, default=comparison.TFIDF_SWEEP[1],
                    help="upper end of the lexical (TF-IDF) sweep")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--unweighted", action="store_true",
                    help="use hop count instead of 1-weight as edge distance")
    ap.add_argument("--out", type=str, default=None,
                    help="default: path_length_vs_threshold.png under [corpus].output_dir")
    args = ap.parse_args()

    weighted = not args.unweighted
    a, b = comparison.parse_pair(ap, args)
    cfg = corpus_config.load_or_exit()

    print(f"Loading {comparison.pair_title(a, b)}…")
    loaded = comparison.load_pair(cfg, a, b)
    n = loaded.n
    ranges = {s: comparison.sweep_range(s, (args.min, args.max),
                                        (args.tfidf_min, args.tfidf_max))
              for s in (a, b)}
    thresholds = {s: np.linspace(*ranges[s], args.steps) for s in (a, b)}
    differ = ranges[a] != ranges[b]

    print("Computing similarities…")
    apl, lcc = {}, {}
    for s in (a, b):
        iu, ju, sims = upper_tri(loaded.spaces[s])
        apl[s], lcc[s] = sweep(iu, ju, sims, thresholds[s], n, weighted,
                               comparison.label(s))

    # B is drawn at A's x positions; a top axis gives B's own thresholds.
    x = thresholds[a]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    for s in (a, b):
        ax1.plot(x, apl[s], "-o", label=f"{comparison.label(s)} ({s}) (APL)",
                 color=comparison.COLORS[s], markersize=4)
    ax1.set_xlabel(comparison.sweep_xlabel(a, differ))
    comparison.top_threshold_axis(ax1, ranges[a], ranges[b], b)
    ylabel = "avg shortest path length  (weighted, dist = 1 - sim)" if weighted \
             else "avg shortest path length  (hops)"
    ax1.set_ylabel(ylabel)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    for s in (a, b):
        ax2.plot(x, lcc[s], "--", label=f"{comparison.label(s)} ({s}) (LCC frac)",
                 color=comparison.COLORS[s], alpha=0.5)
    ax2.set_ylabel("largest-component fraction")
    ax2.set_ylim(0, 1.02)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", fontsize=9)

    ax1.set_title(f"Avg shortest path length vs. threshold  (n = {n} papers)")
    fig.tight_layout()
    out = comparison.ensure_parent(
        comparison.output_path(cfg, args.out, "path_length_vs_threshold.png"))
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")

    cols = [f"threshold_{a}", f"threshold_{b}",
            f"apl_{a}", f"lcc_{a}", f"apl_{b}", f"lcc_{b}"]
    widths = [max(len(c), 10) for c in cols]
    print("\n" + "  ".join(f"{c:>{w}}" for c, w in zip(cols, widths)))
    for row in zip(thresholds[a], thresholds[b], apl[a], lcc[a], apl[b], lcc[b]):
        cells = [f"{v:{w}.3f}" if i < 2 else f"{v:{w}.4f}"
                 for i, (w, v) in enumerate(zip(widths, row))]
        print("  ".join(cells))


if __name__ == "__main__":
    main()
