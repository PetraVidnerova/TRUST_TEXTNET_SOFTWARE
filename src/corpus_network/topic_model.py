"""
Topic modelling with BERTopic using pre-computed embeddings.

Pipeline:
    embeddings for the selected representation space
    → UMAP (via BERTopic internals)
    → HDBSCAN (via BERTopic internals)
    → c-TF-IDF on abstracts → topic labels

Output:
    the configured "clusters" artifact — carries paper_id through and adds
                           column  cluster_topic
                           (−1 = noise/no abstract), or cluster_topic_ft /
                           cluster_topic_tfidf for the other spaces
    the matching "topic_labels*" artifact — {topic_id: "label string"}
    the "clusters_record" artifact — the column's space, method, parameters,
                           input digest and labels file (analysis_record.py)

The space is asked for by name, so it is refused — before anything is fitted
or written — when `[spaces.<name>].enabled` is false, when its array has not
been built, or when the array's build record does not match the clusters
table's paper_id sequence.  Without a clusters table the index is used —
the semantic space's, or the lexical one's when that is the only space built
(paper_identity.index_path).  --tfidf fits on the precomputed lexical vectors,
so no model is downloaded.  Each document is the abstract of the paper in that
table row, joined from the canonical table on paper_id; a paper missing from
the canonical table is refused.  A disabled space's stale columns are dropped.

Every path and hyperparameter comes from the corpus configuration
(see corpus_config.py).

Usage:
    uv run python3 -m corpus_network.topic_model           # semantic embeddings
    uv run python3 -m corpus_network.topic_model --ft      # fine-tuned embeddings
    uv run python3 -m corpus_network.topic_model --tfidf   # TF-IDF (lexical) embeddings
    uv run python3 -m corpus_network.topic_model --config other_corpus.toml
"""
import argparse
import json
import os

import pandas as pd
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

from corpus_network import analysis_record
from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

# Identifiers are opaque strings; pandas would coerce a numeric one to a number.
ID = paper_identity.ID_COLUMN
ID_DTYPE = {ID: str}

CANONICAL_FILE     = CFG.artifact("canonical")
CLUSTERS_FILE      = CFG.artifact("clusters")

# UMAP settings (same as cluster_papers.py for consistency)
umap_model = UMAP(
    n_components=int(CFG.get("topics.umap_n_components", 15)),
    n_neighbors=int(CFG.get("topics.umap_n_neighbors", 8)),
    min_dist=float(CFG.get("topics.umap_min_dist", 0.0)),
    metric="cosine",
    random_state=int(CFG.get("topics.random_state", 42)),
)

# HDBSCAN settings
hdbscan_model = HDBSCAN(
    min_cluster_size=int(CFG.get("topics.hdbscan_min_cluster_size", 15)),
    min_samples=int(CFG.get("topics.hdbscan_min_samples", 2)),
    metric="euclidean",
    cluster_selection_method="leaf",
    prediction_data=True,   # required for BERTopic soft clustering
)


# Flag → (space, clusters column).  The labels file comes from the registry.
SPACE_FOR_FLAG = {"tfidf": ("lexical", "cluster_topic_tfidf"),
                  "ft": ("finetuned", "cluster_topic_ft"),
                  None: ("semantic", "cluster_topic")}


def topic_params():
    return {"umap_n_neighbors": umap_model.n_neighbors,
            "umap_n_components": umap_model.n_components,
            "umap_min_dist": umap_model.min_dist,
            "umap_metric": "cosine",
            "random_state": umap_model.random_state,
            "hdbscan_min_cluster_size": hdbscan_model.min_cluster_size,
            "hdbscan_min_samples": hdbscan_model.min_samples,
            "hdbscan_metric": "euclidean",
            "cluster_selection_method": "leaf",
            "ngram_max": int(CFG.get("topics.ngram_max", 2)),
            "min_df": int(CFG.get("topics.min_df", 2)),
            "nr_topics": CFG.get("topics.nr_topics", "auto")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ft", action="store_true",
                       help="Use fine-tuned SPECTER2 embeddings")
    group.add_argument("--tfidf", action="store_true",
                       help="Use TF-IDF embeddings (lexical) to drive the clustering")
    args = parser.parse_args()

    flag = "tfidf" if args.tfidf else "ft" if args.ft else None
    space, cluster_col = SPACE_FOR_FLAG[flag]
    method = analysis_record.METHODS[cluster_col]
    labels_file = CFG.artifact(method.labels_key)

    # The topic column lands in the clusters table, so that table's paper_id
    # sequence is what the array is proven against and what the documents
    # follow: row i of the array, document i and table row i are one paper.
    # Without a clusters table it is the index — whichever space's index is
    # the authority (paper_identity.index_path), so a corpus without the
    # semantic space still has one.
    if os.path.exists(CLUSTERS_FILE):
        clusters_table = CLUSTERS_FILE
    else:
        clusters_table = paper_identity.index_path(CFG)
        if clusters_table is None:
            corpus_config.fail(paper_identity.no_index_message(CFG))
    if not os.path.exists(CANONICAL_FILE):
        corpus_config.fail(f"{CANONICAL_FILE} not found — the documents are "
                           "its abstracts; run csv2csv.py first")
    clusters_df = pd.read_csv(clusters_table, dtype=ID_DTYPE)
    clusters_df, how, problems = paper_identity.ensure_frame_identity(
        clusters_df, CFG, table=clusters_table)
    if how not in (None, "present"):
        print(f"  attached {ID} from {how}")
    for problem in problems:
        print(f"  warning: {problem}")
    table_ids = ([] if problems or ID not in clusters_df.columns else
                 ["" if pd.isna(v) else str(v).strip() for v in clusters_df[ID]])

    print("Loading data…")
    loaded = analysis_record.space_array(CFG, space, table_ids, requested=True,
                                         table=clusters_table)
    embeddings = loaded.array
    print(f"  Embeddings: {loaded.path} ({space} space, aligned with "
          f"{clusters_table})")

    # Abstracts come from the canonical corpus table — the one every other
    # table is derived from, and present whether or not annotation is on —
    # joined on paper_id, never paired by position.
    abs_file = CANONICAL_FILE
    df = pd.read_csv(abs_file, dtype=ID_DTYPE).fillna("")
    if ID not in df.columns:
        corpus_config.fail(f"{abs_file} carries no {ID} column, so its abstracts "
                           "cannot be joined to the papers — run "
                           "migrate_identity.py")
    abstract_by_id = {str(pid).strip(): str(text)
                      for pid, text in zip(df[ID], df["abstract"])}
    missing = [pid for pid in table_ids if pid not in abstract_by_id]
    if missing:
        corpus_config.fail(
            f"{len(missing)} of {len(table_ids)} papers in {clusters_table} are "
            f"not in {abs_file} (first: {missing[0]!r}) — the two describe "
            "different corpora; re-run the pipeline from ingest")
    docs = [abstract_by_id[pid] if abstract_by_id[pid].strip() else ""
            for pid in table_ids]
    print(f"  {len(docs)} documents, {sum(1 for d in docs if not d.strip())} without abstract")
    clusters_df = analysis_record.drop_disabled(CFG, clusters_df)

    # BERTopic's UMAP and HDBSCAN are order-sensitive in the same way
    # cluster_papers.py's are, and the topic numbering feeds the label file, so
    # the fit runs in canonical identifier order and the assignments are put
    # back into table order afterwards.
    order = paper_identity.CanonicalOrder(table_ids)
    print(f"  fitting in canonical {ID} order")

    print("Fitting BERTopic…")
    vectorizer = CountVectorizer(
        stop_words="english",
        # include bigrams for richer labels
        ngram_range=(1, int(CFG.get("topics.ngram_max", 2))),
        min_df=int(CFG.get("topics.min_df", 2)),
    )
    topic_model = BERTopic(
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        calculate_probabilities=False,
        verbose=True,
        nr_topics=CFG.get("topics.nr_topics", "auto"),
    )
    try:
        topics, _ = topic_model.fit_transform(order.reorder(docs),
                                              embeddings=order.apply(embeddings))
        topics = order.restore(topics)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))

    topic_info = topic_model.get_topic_info()
    print("\nTopics found:")
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            print(f"  noise: {row['Count']} papers")
        else:
            words = ", ".join(w for w, _ in topic_model.get_topic(tid)[:6])
            print(f"  topic {tid}: {row['Count']} papers  [{words}]")

    # Build label map: topic_id → short label from top keywords
    labels = {}
    for _, row in topic_info.iterrows():
        tid = row["Topic"]
        if tid == -1:
            labels["-1"] = "Noise"
        else:
            words = [w for w, _ in topic_model.get_topic(tid)[:4]]
            labels[str(tid)] = ", ".join(words)

    CFG.ensure_output_dir()
    tmp = labels_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    os.replace(tmp, labels_file)
    print(f"\nWritten {labels_file}")

    # The topics are already in table order: no merge step.
    clusters_df[cluster_col] = topics
    record = analysis_record.write(CFG, clusters_df, {
        cluster_col: analysis_record.entry(method, topic_params(), loaded.path,
                                           loaded.sha256, labels=labels_file)})
    print(f"Written {CLUSTERS_FILE}  (added {cluster_col} column)")
    print(f"Written {record}")


if __name__ == "__main__":
    main()
