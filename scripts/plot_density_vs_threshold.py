"""
Sweep the cosine-similarity threshold and plot graph density vs threshold
for the similarity graphs of two representation spaces.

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
    uv run python3 scripts/plot_density_vs_threshold.py
    uv run python3 scripts/plot_density_vs_threshold.py --min 0.5 --max 0.99 --steps 50
    uv run python3 scripts/plot_density_vs_threshold.py --out density_vs_threshold.png
    uv run python3 scripts/plot_density_vs_threshold.py --spaces semantic lexical
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics.pairwise import cosine_similarity

import comparison
from corpus_network import corpus_config


def upper_tri_sims(embeddings: np.ndarray) -> np.ndarray:
    sim = cosine_similarity(embeddings).astype(np.float32)
    iu, ju = np.triu_indices(len(embeddings), k=1)
    return sim[iu, ju]


def densities(sims: np.ndarray, thresholds: np.ndarray, n_nodes: int) -> np.ndarray:
    total_pairs = n_nodes * (n_nodes - 1) / 2  # == len(sims)
    sorted_sims = np.sort(sims)
    # count of sims >= t  ==  len - searchsorted(left)
    counts = len(sorted_sims) - np.searchsorted(sorted_sims, thresholds, side="left")
    return counts / total_pairs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(ap)
    comparison.add_pair_argument(ap)
    ap.add_argument("--min", type=float, default=0.5)
    ap.add_argument("--max", type=float, default=0.99)
    ap.add_argument("--tfidf-min", type=float, default=comparison.TFIDF_SWEEP[0],
                    help="lower end of the lexical (TF-IDF) sweep; --min/--max sweep "
                         "the semantic and fine-tuned spaces")
    ap.add_argument("--tfidf-max", type=float, default=comparison.TFIDF_SWEEP[1],
                    help="upper end of the lexical (TF-IDF) sweep")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", type=str, default=None,
                    help="default: density_vs_threshold.png under [corpus].output_dir")
    ap.add_argument("--logy", action="store_true", help="use log scale for density axis")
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
    differ = ranges[a] != ranges[b]

    print("Computing similarities…")
    dens = {s: densities(upper_tri_sims(loaded.spaces[s]), thresholds[s], n)
            for s in (a, b)}

    fig, ax = plt.subplots(figsize=(8, 5))
    for s in (a, b):
        # B is drawn at A's x positions; a top axis gives B's own thresholds.
        ax.plot(thresholds[a], dens[s], label=f"{comparison.label(s)} ({s})",
                linewidth=2, color=comparison.COLORS[s])
    ax.set_xlabel(comparison.sweep_xlabel(a, differ))
    comparison.top_threshold_axis(ax, ranges[a], ranges[b], b)
    ax.set_ylabel("graph density")
    ax.set_title(f"Density vs. threshold  (n = {n} papers)")
    if args.logy:
        ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = comparison.ensure_parent(
        comparison.output_path(cfg, args.out, "density_vs_threshold.png"))
    fig.savefig(out, dpi=150)
    print(f"Wrote {out}")

    cols = [f"threshold_{a}", f"threshold_{b}", f"density_{a}", f"density_{b}"]
    print("\n" + "  ".join(f"{c:>{max(len(c), 10)}}" for c in cols))
    for row in zip(thresholds[a], thresholds[b], dens[a], dens[b]):
        cells = [f"{v:{max(len(c), 10)}.3f}" if i < 2 else f"{v:{max(len(c), 10)}.6f}"
                 for i, (c, v) in enumerate(zip(cols, row))]
        print("  ".join(cells))


if __name__ == "__main__":
    main()
