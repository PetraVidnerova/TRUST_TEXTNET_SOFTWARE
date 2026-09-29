"""
Export a representation space's similarity graph to GEXF for Gephi.

Node id:         paper_id (from the index CSV, the authority mapping id → row)
Node attributes: title, authors, year, doi, openalex_id
Node viz:        position, colour (by year, bounds from
                 [viewer].year_min / year_max, or the corpus's own
                 min / max year where unset), size
Edge weight:     cosine similarity

The space's array is proven against the index's paper_ids before any layout or
edge work: a disabled, unbuilt or diverged space is refused non-zero with the
reason.  Edges are built a row block at a time by graph_construction — never a
dense N x N matrix — and honour [spaces.<name>].strategy: under "knn" the
threshold is ignored.

Positions come from graph_layout's canonical-order UMAP through the viewer's
per-space layout cache, {prefix}_layout*.csv: read when it covers this corpus,
otherwise computed and written.  The cache is keyed by paper_id only, so after
re-embedding a space refresh it with
``uv run python3 -m corpus_network.graph_layout --space <name> --force``.

Usage:
    uv run python3 -m corpus_network.export_gephi                       # semantic space, its configured threshold
    uv run python3 -m corpus_network.export_gephi --threshold 0.95      # override the threshold
    uv run python3 -m corpus_network.export_gephi --space lexical       # another space
    uv run python3 -m corpus_network.export_gephi --config corpus.toml
"""
import argparse
import os

import networkx as nx
import numpy as np

from corpus_network import analysis_record
from corpus_network import corpus_config
from corpus_network import graph_construction
from corpus_network import graph_layout
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

#: Space → the artifact key of its GEXF file.
GEXF_ARTIFACTS = {
    "semantic": "gexf_semantic",
    "finetuned": "gexf_finetuned",
    "lexical": "gexf_lexical",
}

NO_YEAR_RGB = (136, 136, 136)


def year_to_rgb(year_str, year_min: int, year_max: int) -> tuple[int, int, int]:
    """Blue (``year_min``) → orange (``year_max``); grey when there is no year."""
    try:
        y = int(float(str(year_str).strip()))
    except (ValueError, TypeError, OverflowError):
        return NO_YEAR_RGB
    t = max(0.0, min(1.0, (y - year_min) / max(year_max - year_min, 1)))
    return (int(30 + t * 220), int(100 - t * 60), int(220 - t * 190))


def _text(row: dict, key: str) -> str:
    return str(row.get(key) or "").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--space", default="semantic", choices=corpus_config.SPACE_NAMES,
                        help="representation space to export (default: semantic)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="minimum cosine similarity for an edge (default: "
                             "[spaces.<space>].threshold); ignored when the "
                             "space's strategy is \"knn\"")
    args = parser.parse_args()
    cfg = CFG
    space = args.space

    index_path = cfg.artifact("index")
    if not os.path.exists(index_path):
        corpus_config.fail(f"{index_path} not found — it names the papers the "
                           "graph's nodes are; write it with "
                           "embed_specter2.py --index-only")
    rows = paper_identity.read_table(index_path)
    paper_ids = [str(row.get(paper_identity.ID_COLUMN) or "").strip() for row in rows]

    # Refuses a disabled, unbuilt, diverged or id-less space before any work.
    loaded = analysis_record.space_array(cfg, space, paper_ids, requested=True,
                                         table=index_path)
    embeddings = np.asarray(loaded.array, dtype=np.float32)
    print(f"Loaded {space} space: {loaded.path} ({len(embeddings)} papers), "
          f"proven against {index_path}")

    strategy = graph_construction.strategy_for(cfg, space)
    how = graph_construction.describe(cfg, space, args.threshold)
    if strategy == graph_construction.STRATEGY_KNN and args.threshold is not None:
        print(f"  note: --threshold {args.threshold} is ignored — "
              f"[spaces.{space}].strategy = \"knn\"")

    # [viewer].year_min / year_max, or the corpus's own range where unset.
    year_min, year_max = corpus_config.year_range(cfg, [row.get("year") for row in rows])

    print("Computing layout…")
    coords, layout_how = graph_layout.coordinates(cfg, space, embeddings, paper_ids)
    print(f"  layout: {layout_how}")

    print("Building graph…")
    G = nx.Graph()
    for i, (pid, row) in enumerate(zip(paper_ids, rows)):
        r, g, b = year_to_rgb(row.get("year"), year_min, year_max)
        title = _text(row, "title")
        G.add_node(
            pid,
            label=(title or pid)[:80],
            title=title,
            authors=_text(row, "authors"),
            year=_text(row, "year"),
            doi=_text(row, "doi"),
            openalex_id=_text(row, "openalex_id"),
            viz={
                "position": {"x": float(coords[i, 0]), "y": float(coords[i, 1]), "z": 0.0},
                "color":    {"r": r, "g": g, "b": b, "a": 1.0},
                "size":     10.0,
            },
        )

    print(f"Building edges ({how})…")
    for i, j, w in graph_construction.iter_edges_for_space(
            cfg, space, embeddings, threshold=args.threshold):
        G.add_edge(paper_ids[i], paper_ids[j], weight=float(w))

    print(f"\nGraph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges "
          f"({space} space, {how})")

    output = cfg.artifact(GEXF_ARTIFACTS[space])
    out_dir = os.path.dirname(output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    print(f"Writing {output}…")
    tmp = output + ".tmp"
    nx.write_gexf(G, tmp)
    os.replace(tmp, output)
    print(f"Done → {output}")
    print("\nIn Gephi:")
    print(f"  File → Open → {output}")
    print("  Appearance → Edges → Weight  (to visualise edge strength)")
    print("  Filters → Edge Weight  (to dynamically adjust threshold)")


if __name__ == "__main__":
    main()
