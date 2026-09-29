"""
Cluster papers using UMAP + HDBSCAN, or Louvain on a similarity graph.

Feature sources:
  embeddings  — semantic (SPECTER2) embeddings, UMAP → HDBSCAN
  tfidf       — lexical (TF-IDF) embeddings,    UMAP → HDBSCAN
  keywords    — TF-IDF on extracted keyphrases, UMAP → HDBSCAN.  Needs the
                keyphrase table (extract_keywords.py): asked for by name
                without it the method is refused; `all` skips both keyword
                methods and says why
  stance      — stance vectors over the configured claims (no UMAP needed),
                HDBSCAN directly.  Only with the annotation plugin on
                ([annotation].enabled) and its NLI table built
                (classify_theses.py); `all` skips it otherwise and says why
  louvain_*   — Louvain community detection on the corresponding similarity
                graph (no noise label — all papers assigned to a community)

Every path, threshold and hyperparameter below comes from the corpus
configuration (see corpus_config.py). Each representation space carries its own
similarity threshold: lexical and semantic cosines live roughly 1.5 orders of
magnitude apart.

The louvain_* similarity graphs are built by graph_construction.py, a row block
at a time, so the similarity scratch is min(block, N) x N instead of the dense
N x N (kNN adds an int64 index array and the edge accumulator on top). Each
space decides for itself whether its graph is every pair above its threshold or
each paper's nearest neighbours (`[spaces.<name>].strategy`).

Representation spaces (analysis_record.py): a method computed from a space
honours `[spaces.<name>].enabled`, and its array is proven against the cluster
table's `paper_id` sequence with the alignment guard before anything is
fitted.  A fresh table starts from the index of whichever space is the index
authority (paper_identity.index_path): the semantic one when it is built,
otherwise the lexical one, so a lexical-only corpus clusters too.  Asked for by name, a disabled or unbuilt space is refused; under `all`
it is skipped with the reason printed.  An array that has diverged from the
table — or has no build record — is refused either way, before any fit, so
nothing is written.  A disabled space's stale columns are dropped.  A space
method needs verified identifiers; only the keyword methods still fall back to
row order without them.

Output: the configured "clusters" artifact, with one cluster_* column per
method that has been run (−1 = noise) — a method that was not run writes no
column, and keeps whatever column the table already had.  The table carries
each paper's `paper_id` through from the index, so downstream joins are by
identity.  After every write, the "clusters_record" artifact says which space,
method, parameters and input (with its digest) produced each column.

Usage:
    uv run python3 -m corpus_network.cluster_papers               # all methods
    uv run python3 -m corpus_network.cluster_papers --method embeddings
    uv run python3 -m corpus_network.cluster_papers --method keywords
    uv run python3 -m corpus_network.cluster_papers --method stance
    uv run python3 -m corpus_network.cluster_papers --method louvain_embeddings
    uv run python3 -m corpus_network.cluster_papers --method louvain_keywords
    uv run python3 -m corpus_network.cluster_papers --method embeddings_ft
    uv run python3 -m corpus_network.cluster_papers --method louvain_embeddings_ft
    uv run python3 -m corpus_network.cluster_papers --method tfidf
    uv run python3 -m corpus_network.cluster_papers --method louvain_tfidf
    uv run python3 -m corpus_network.cluster_papers --config other_corpus.toml
"""
import argparse
import os

import numpy as np
import pandas as pd
import umap
import hdbscan
from collections import Counter

from corpus_network import analysis_record
from corpus_network import annotation
from corpus_network import corpus_config
from corpus_network import graph_construction
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

# TF-IDF cosine similarities are far smaller than SPECTER2's (~0.02 median vs
# ~0.91), so the lexical similarity graph carries its own, much lower threshold.
SPACE_THRESHOLD = {
    "semantic":  float(CFG.get("spaces.semantic.threshold", 0.94)),
    "finetuned": float(CFG.get("spaces.finetuned.threshold", 0.94)),
    "lexical":   float(CFG.get("spaces.lexical.threshold", 0.10)),
}
KEYWORDS_FILE   = CFG.artifact("keywords")
OUTPUT_FILE     = CFG.artifact("clusters")

UMAP_N_COMPONENTS = int(CFG.get("clustering.umap_n_components", 15))
UMAP_MIN_DIST     = float(CFG.get("clustering.umap_min_dist", 0.0))
UMAP_RANDOM_STATE = int(CFG.get("clustering.random_state", 42))

NN_EMBEDDINGS = int(CFG.get("clustering.umap_n_neighbors_embeddings", 8))
NN_LEXICAL    = int(CFG.get("clustering.umap_n_neighbors_lexical", 15))
NN_KEYWORDS   = int(CFG.get("clustering.umap_n_neighbors_keywords", 15))

HDBSCAN_MIN_CLUSTER_SIZE = int(CFG.get("clustering.hdbscan_min_cluster_size", 30))
HDBSCAN_MIN_SAMPLES      = int(CFG.get("clustering.hdbscan_min_samples", 2))
HDBSCAN_STANCE_MIN_CLUSTER_SIZE = int(
    CFG.get("clustering.hdbscan_stance_min_cluster_size", 15))
LOUVAIN_MIN_SHARED_KW = int(CFG.get("clustering.louvain_min_shared_keywords", 2))
LOUVAIN_SEED          = int(CFG.get("clustering.louvain_seed", 42))

STANCE_ENC = {"supports": 1, "opposes": -1, "neutral": 0}
STANCE_COLUMN = "cluster_stance"

# Identifiers are opaque strings. Read them as such: pandas would turn a purely
# numeric one into an int ("0012345" → 12345) or, with any blank in the column,
# into a float, and every downstream join on it would then miss.
ID_DTYPE = {paper_identity.ID_COLUMN: str}


def read_id_table(path):
    return pd.read_csv(path, dtype=ID_DTYPE)


def check_donor(df, path, order):
    """Refuse a feature table that is not this corpus in this order.

    The canonical order is built from the index/cluster table, but the keyword
    and stance matrices come from their own CSVs. If one of those is in a
    different row order, permuting it by this order scrambles the features
    rather than merely offsetting them — a length check cannot see that, so the
    identifiers are compared position by position.
    """
    if not order.usable:
        return
    if paper_identity.ID_COLUMN not in df.columns:
        raise paper_identity.IdentityError(
            f"{path} carries no {paper_identity.ID_COLUMN!r} column, so it "
            "cannot be confirmed to describe the same papers in the same order "
            "as the corpus table — run migrate_identity.py")
    problems = paper_identity.compare_id_sequences(
        [str(v or "").strip() for v in df[paper_identity.ID_COLUMN]],
        order.paper_ids, left=path, right="the corpus table")
    if problems:
        raise paper_identity.IdentityError(paper_identity.describe_problems(
            problems, f"{path} is not aligned with the corpus table"))


KEYWORD_METHODS = ("keywords", "louvain_keywords")


def keywords_absent_reason():
    """Why the keyword methods cannot run, or None when they can."""
    if os.path.exists(KEYWORDS_FILE):
        return None
    return (f"no keyphrases: {KEYWORDS_FILE} does not exist "
            "(run extract_keywords.py)")


def load_keyword_tfidf():
    from sklearn.feature_extraction.text import TfidfVectorizer
    print("Building TF-IDF matrix from keywords…")
    df = read_id_table(KEYWORDS_FILE)
    docs = [
        " ".join(
            k.strip().lower().replace(" ", "_")
            for k in str(row.get("keywords") or "").split(";") if k.strip()
        )
        for _, row in df.iterrows()
    ]
    vec = TfidfVectorizer(token_pattern=r"[^\s]+")
    mat = vec.fit_transform(docs).toarray().astype(np.float32)
    n_empty = sum(1 for d in docs if not d.strip())
    print(f"  {mat.shape[0]} papers × {mat.shape[1]} keyword features  ({n_empty} with no keywords)")
    return mat, NN_KEYWORDS, df  # n_neighbors tuned for keyword space


def load_stance(paper_ids):
    """Stance vectors over the configured claims, from the NLI source.

    Joined on paper_id, row by row of the cluster table; a paper the NLI table
    has not classified on a claim counts as neutral there.  Returns None, having
    said why, when the NLI table is not there to read.
    """
    print("Building stance matrix from the NLI annotation source…")
    claims = [c["key"] for c in annotation.claims(CFG)]
    loaded = annotation.load_sources(CFG, paper_ids, only=[annotation.NLI_SOURCE])
    if not loaded:
        return None
    data = loaded[0].data
    mat = np.array([
        [STANCE_ENC.get(data.get(pid, {}).get(k, ("neutral", ""))[0], 0)
         for k in claims]
        for pid in paper_ids
    ], dtype=np.float32)
    print(f"  {mat.shape[0]} papers × {mat.shape[1]} stance features "
          f"({len(data)} classified)")
    return mat


def run_clustering(matrix, n_neighbors, name, order):
    """UMAP → HDBSCAN for high-dimensional feature spaces.

    Runs in canonical order so the result depends on which papers are in the
    corpus, not on the order they were ingested in.  The order is passed in
    rather than read from module state, so calling this directly cannot quietly
    get row-order behaviour instead.
    """
    print(f"UMAP reduction for {name} (n_neighbors={n_neighbors})…")
    reducer = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=n_neighbors,
        min_dist=UMAP_MIN_DIST,
        metric="cosine",
        random_state=UMAP_RANDOM_STATE,
    )
    reduced = reducer.fit_transform(order.apply(matrix))
    labels = _hdbscan(reduced, name, min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE)
    return order.restore(labels)


def _louvain_on_graph(G, n_nodes, order):
    """Run Louvain on a pre-built graph, collapse singletons to noise.

    The graph is rebuilt with both its nodes *and its edges* in canonical order.
    Nodes alone are not enough: networkx stores each node's adjacency in
    insertion order and Louvain breaks an equal modularity gain by the
    first-seen neighbour, so on an integer-weighted graph — the keyword
    co-occurrence graph, whose weights are shared-keyword counts — ties are
    common and the partition still moved with the ingest order.  Edges keep
    their table-row endpoints, so the labels returned are indexed by table row.
    """
    import networkx as nx
    from networkx.algorithms.community import louvain_communities
    ordered = nx.Graph()
    ordered.add_nodes_from(order.nodes(n_nodes))
    ordered.add_edges_from(sorted(
        ((u, v, data) for u, v, data in G.edges(data=True)),
        key=lambda e: sorted((order.rank(e[0]), order.rank(e[1])))))
    communities = louvain_communities(ordered, weight="weight", seed=LOUVAIN_SEED)
    # Largest first, and among equal sizes the one whose first paper comes first
    # canonically — so community numbers are a function of the corpus too.
    communities = sorted(
        communities,
        key=lambda c: (-len(c), min(order.rank(n) for n in c)))
    real    = [c for c in communities if len(c) > 1]
    n_noise = sum(len(c) for c in communities if len(c) == 1)
    labels  = [-1] * n_nodes
    for cid, community in enumerate(real):
        for node in community:
            labels[node] = cid
    print(f"  {len(real)} communities, {n_noise} singletons → noise")
    counts = Counter(labels)
    for cid in sorted(c for c in counts if c >= 0):
        print(f"    community {cid}: {counts[cid]} papers")
    return labels


def _similarity_graph(embeddings, space, threshold):
    """The similarity graph of one representation space, built edge by edge.

    graph_construction decides *which* edges from `[spaces.<space>]` — the
    threshold strategy with this space's own threshold, or kNN — and emits them
    a row block at a time, so a corpus of ten thousand papers never costs an
    N x N matrix here.  Insertion order does not matter: `_louvain_on_graph`
    rebuilds the graph in canonical order before running Louvain.
    """
    import networkx as nx
    print(f"  Building similarity graph "
          f"({graph_construction.describe(CFG, space, threshold)})…")
    G = nx.Graph()
    G.add_nodes_from(range(len(embeddings)))
    for i, j, w in graph_construction.iter_edges_for_space(
            CFG, space, embeddings, threshold=threshold):
        G.add_edge(i, j, weight=w)
    print(f"  {G.number_of_edges()} edges")
    return G


def run_louvain_space(loaded, order):
    """Louvain on one representation space's similarity graph."""
    print(f"Louvain ({loaded.space}): {loaded.path}")
    embeddings = loaded.array.astype(np.float32)
    G = _similarity_graph(embeddings, loaded.space, SPACE_THRESHOLD[loaded.space])
    return _louvain_on_graph(G, len(embeddings), order)


def run_louvain_keywords(order):
    """Louvain on keyword co-occurrence graph."""
    import networkx as nx
    min_shared = LOUVAIN_MIN_SHARED_KW
    print("Louvain (keywords): loading keywords…")
    df = read_id_table(KEYWORDS_FILE)
    check_donor(df, KEYWORDS_FILE, order)
    kw_sets = [
        set(k.strip().lower() for k in str(row.get("keywords") or "").split(";") if k.strip())
        for _, row in df.iterrows()
    ]
    n = len(kw_sets)
    print(f"  Building keyword co-occurrence graph (min shared={min_shared})…")
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            shared = len(kw_sets[i] & kw_sets[j])
            if shared >= min_shared:
                G.add_edge(i, j, weight=shared)
    print(f"  {G.number_of_edges()} edges")
    return _louvain_on_graph(G, n, order)


def run_stance_clustering(matrix, order):
    """Direct HDBSCAN on the claim-stance vectors (no UMAP needed)."""
    labels = _hdbscan(order.apply(matrix), "stance",
                      min_cluster_size=HDBSCAN_STANCE_MIN_CLUSTER_SIZE)
    return order.restore(labels)


def _hdbscan(matrix, name, min_cluster_size):
    print(f"HDBSCAN clustering for {name}…")
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=HDBSCAN_MIN_SAMPLES,
        metric="euclidean",
        cluster_selection_method="leaf",
    )
    labels = clusterer.fit_predict(matrix)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    print(f"  {n_clusters} clusters, {n_noise} noise points")
    counts = Counter(labels)
    for cid in sorted(counts):
        tag = f"cluster {cid}" if cid >= 0 else "noise"
        print(f"    {tag}: {counts[cid]} papers")
    return labels


# --method name → the cluster_* column it writes (analysis_record.METHODS says
# which space, if any, each column is computed from).
METHOD_COLUMNS = {
    "embeddings":            "cluster_embeddings",
    "keywords":              "cluster_keywords",
    "stance":                STANCE_COLUMN,
    "louvain_embeddings":    "cluster_louvain_embeddings",
    "louvain_keywords":      "cluster_louvain_keywords",
    "embeddings_ft":         "cluster_embeddings_ft",
    "louvain_embeddings_ft": "cluster_louvain_embeddings_ft",
    "tfidf":                 "cluster_tfidf",
    "louvain_tfidf":         "cluster_louvain_tfidf",
}

# UMAP n_neighbors per space, tuned to each (the lexical space is high-dim).
SPACE_NEIGHBORS = {"semantic": NN_EMBEDDINGS, "finetuned": NN_EMBEDDINGS,
                   "lexical": NN_LEXICAL}


def umap_hdbscan_params(n_neighbors):
    return {"umap_n_neighbors": n_neighbors,
            "umap_n_components": UMAP_N_COMPONENTS,
            "umap_min_dist": UMAP_MIN_DIST,
            "umap_metric": "cosine",
            "random_state": UMAP_RANDOM_STATE,
            "hdbscan_min_cluster_size": HDBSCAN_MIN_CLUSTER_SIZE,
            "hdbscan_min_samples": HDBSCAN_MIN_SAMPLES,
            "hdbscan_metric": "euclidean",
            "cluster_selection_method": "leaf"}


def louvain_space_params(space):
    """What decided the graph Louvain ran on: the space's strategy and cut."""
    strategy = graph_construction.strategy_for(CFG, space)
    params = {"strategy": strategy}
    if strategy == graph_construction.STRATEGY_KNN:
        params["knn_k"] = graph_construction.knn_k_for(CFG, space)
    else:
        params["threshold"] = SPACE_THRESHOLD[space]
    params["seed"] = LOUVAIN_SEED
    return params


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--method", choices=[*METHOD_COLUMNS, "all"],
                        default="all")
    args = parser.parse_args()
    requested = args.method != "all"
    wanted = set(METHOD_COLUMNS) if not requested else {args.method}

    # Stance clustering belongs to the annotation plugin.  Asked for by name
    # with the plugin off it is refused; under `all` it is skipped, said so.
    annotation_on = annotation.enabled(CFG)
    if args.method == "stance" and not annotation_on:
        corpus_config.fail(
            "--method stance needs the annotation plugin: set "
            "[annotation].enabled = true and declare [[annotation.claims]] in "
            "the corpus configuration, then run classify_theses.py")
    if args.method == "all" and not annotation_on:
        print("cluster_papers.py: stance clustering skipped: annotation is off "
              "([annotation].enabled = false).")
        wanted.discard("stance")

    # The keyword methods read the keyphrase table and nothing else.  Asked for
    # by name without it they are refused; under `all` they are skipped, said so.
    keyword_gap = keywords_absent_reason()
    if keyword_gap:
        if args.method in KEYWORD_METHODS:
            corpus_config.fail(f"--method {args.method} needs keyphrases: "
                               f"{keyword_gap}")
        for name in KEYWORD_METHODS:
            if name in wanted:
                print(f"cluster_papers.py: {name} skipped: {keyword_gap}.")
                wanted.discard(name)

    # Start from existing clusters file if present so previous results are
    # preserved; otherwise from the index — whichever space's index is the
    # authority (paper_identity.index_path), so a corpus without the semantic
    # space still has one.
    if os.path.exists(OUTPUT_FILE) and requested:
        source_table = OUTPUT_FILE
    else:
        source_table = paper_identity.index_path(CFG)
        if source_table is None:
            corpus_config.fail(paper_identity.no_index_message(CFG))
    index = read_id_table(source_table)

    # Carry identity through: the cluster table is what the exporters join
    # annotations against, so every row must say which paper it is.  A table
    # written before identity existed gains the column here, by verification
    # against the index rather than on trust.
    index, how, problems = paper_identity.ensure_frame_identity(
        index, CFG, table=source_table)
    if how not in (None, "present"):
        print(f"  attached {paper_identity.ID_COLUMN} from {how}")

    # Clustering runs in identifier order, not table order, so a re-ingest that
    # moves a paper's row cannot move it between clusters.  Only the keyword
    # methods may fall back to row order when identity cannot be established:
    # a space method is refused below, since its array cannot be proven to
    # describe these papers at all.
    ids = (index[paper_identity.ID_COLUMN]
           if paper_identity.ID_COLUMN in index.columns and not problems else [])
    order = paper_identity.CanonicalOrder(ids)
    table_ids = ["" if pd.isna(v) else str(v).strip() for v in ids]
    if order.usable:
        print(f"  clustering in canonical {paper_identity.ID_COLUMN} order "
              f"({len(index)} papers)")
    else:
        for problem in problems:
            print(f"  warning: {problem}")
        print("  warning: no usable identifiers — only the keyword methods fall "
              "back to row order (their results then depend on the order the "
              "corpus was ingested in); every method computed from a "
              "representation space will be refused. Run migrate_identity.py "
              "to attach identifiers")

    # Preflight every requested space method before any fit: a disabled or
    # unbuilt space asked for by name is refused, and under `all` skipped with
    # the reason; a diverged array stops the whole run, so nothing is written
    # and no half-updated table is left behind.
    checks = {}
    for name in sorted(wanted, key=list(METHOD_COLUMNS).index):
        space = analysis_record.METHODS[METHOD_COLUMNS[name]].space
        if space is None:
            continue
        if space not in checks:
            checks[space] = analysis_record.check_space(
                CFG, space, table_ids, requested=requested, table=source_table)
        if isinstance(checks[space], str):
            print(f"cluster_papers.py: {name} skipped: {checks[space]}.")
            wanted.discard(name)

    if not wanted:
        corpus_config.fail(
            "no clustering method can run — every one was skipped above; build "
            f"a representation space with {paper_identity.INDEX_BUILD_STEPS}, "
            "or keyphrases with extract_keywords.py")

    index = analysis_record.drop_disabled(CFG, index)

    loaded = {}

    def space_input(space):
        if space not in loaded:
            loaded[space] = analysis_record.load_checked(checks[space], space)
            print(f"Loaded {space} array {loaded[space].path}: "
                  f"{loaded[space].array.shape[0]} papers × "
                  f"{loaded[space].array.shape[1]} dims")
        return loaded[space]

    entries = {}

    def put(name, labels, params, input_entry):
        column = METHOD_COLUMNS[name]
        index[column] = labels
        entries[column] = input_entry(analysis_record.METHODS[column], params)

    def from_space(space):
        arr = space_input(space)
        return lambda method, params: analysis_record.entry(
            method, params, arr.path, arr.sha256)

    def from_file(path):
        return lambda method, params: analysis_record.file_entry(method, params, path)

    def run_method(name):
        space = analysis_record.METHODS[METHOD_COLUMNS[name]].space
        if name in ("embeddings", "embeddings_ft", "tfidf"):
            nn = SPACE_NEIGHBORS[space]
            put(name, run_clustering(space_input(space).array, nn, name, order),
                umap_hdbscan_params(nn), from_space(space))
        elif name in ("louvain_embeddings", "louvain_embeddings_ft", "louvain_tfidf"):
            put(name, run_louvain_space(space_input(space), order),
                louvain_space_params(space), from_space(space))
        elif name == "keywords":
            mat, nn, donor = load_keyword_tfidf()
            check_donor(donor, KEYWORDS_FILE, order)
            put(name, run_clustering(mat, nn, "keywords", order),
                {**umap_hdbscan_params(nn), "features": "keyword tf-idf"},
                from_file(KEYWORDS_FILE))
        elif name == "louvain_keywords":
            put(name, run_louvain_keywords(order),
                {"min_shared_keywords": LOUVAIN_MIN_SHARED_KW,
                 "seed": LOUVAIN_SEED},
                from_file(KEYWORDS_FILE))
        elif name == "stance":
            ids = [str(v or "").strip() for v in index[paper_identity.ID_COLUMN]] \
                if paper_identity.ID_COLUMN in index.columns else []
            mat = load_stance(ids) if ids and all(ids) else None
            if mat is not None:
                put(name, run_stance_clustering(mat, order),
                    {"hdbscan_min_cluster_size": HDBSCAN_STANCE_MIN_CLUSTER_SIZE,
                     "hdbscan_min_samples": HDBSCAN_MIN_SAMPLES,
                     "hdbscan_metric": "euclidean",
                     "cluster_selection_method": "leaf",
                     "claims": [c["key"] for c in annotation.claims(CFG)]},
                    from_file(annotation.nli_table_path(CFG)))
            elif requested:
                corpus_config.fail(
                    f"no stance data to cluster — {annotation.nli_table_path(CFG)} "
                    "is missing or joins no paper; run classify_theses.py")
            else:
                print("cluster_papers.py: stance clustering skipped: no NLI "
                      "stance table to cluster (run classify_theses.py).")

    # A refusal from the identity layer is a deliberate stop, not a crash.
    # Methods run in METHOD_COLUMNS order, which is the order their columns
    # are added to a fresh table.
    try:
        for name in METHOD_COLUMNS:
            if name in wanted:
                run_method(name)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))

    record = analysis_record.write(CFG, index, entries)
    print(f"\nWritten {OUTPUT_FILE}")
    print(f"Written {record}  ({len(entries)} column(s) recorded)")


if __name__ == "__main__":
    main()
