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

Every path and hyperparameter comes from the corpus configuration
(see corpus_config.py).

Usage:
    uv run python3 topic_model.py           # semantic embeddings
    uv run python3 topic_model.py --ft      # fine-tuned embeddings
    uv run python3 topic_model.py --tfidf   # TF-IDF (lexical) embeddings
    uv run python3 topic_model.py --config other_corpus.toml
"""
import argparse
import json
import numpy as np
import pandas as pd
from bertopic import BERTopic
from umap import UMAP
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer

import corpus_config
import paper_identity

CFG = corpus_config.load_or_exit()

# Identifiers are opaque strings; pandas would coerce a numeric one to a number.
ID_DTYPE = {paper_identity.ID_COLUMN: str}

EMBEDDINGS_FILE    = CFG.artifact("semantic_embeddings")
EMBEDDINGS_FT_FILE = CFG.artifact("finetuned_embeddings")
TFIDF_FILE         = CFG.artifact("lexical_embeddings")
CANONICAL_FILE     = CFG.artifact("canonical")
INDEX_FILE         = CFG.artifact("index")
CLUSTERS_FILE      = CFG.artifact("clusters")
LABELS_FILE        = CFG.artifact("topic_labels")
LABELS_FT_FILE     = CFG.artifact("topic_labels_ft")
LABELS_TFIDF_FILE  = CFG.artifact("topic_labels_lexical")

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ft", action="store_true",
                       help="Use fine-tuned SPECTER2 embeddings")
    group.add_argument("--tfidf", action="store_true",
                       help="Use TF-IDF embeddings (lexical) to drive the clustering")
    args = parser.parse_args()

    if args.tfidf:
        emb_file, cluster_col, labels_file = TFIDF_FILE, "cluster_topic_tfidf", LABELS_TFIDF_FILE
    elif args.ft:
        emb_file, cluster_col, labels_file = EMBEDDINGS_FT_FILE, "cluster_topic_ft", LABELS_FT_FILE
    else:
        emb_file, cluster_col, labels_file = EMBEDDINGS_FILE, "cluster_topic", LABELS_FILE

    print("Loading data…")
    print(f"  Embeddings: {emb_file}")
    embeddings = np.load(emb_file)
    # Abstracts come from the canonical corpus table — the one every other
    # table is derived from, and present whether or not annotation is on.
    abs_file = CANONICAL_FILE
    df = pd.read_csv(abs_file, dtype=ID_DTYPE).fillna("")
    docs = [str(r) if str(r).strip() else "" for r in df["abstract"]]
    print(f"  {len(docs)} documents, {sum(1 for d in docs if not d.strip())} without abstract")

    # The abstracts come from their own table but the embeddings are addressed
    # by index row order, so the two must be the same papers in the same order
    # before a document can be paired with a vector at all.
    align = paper_identity.verify_alignment_with_index(
        df.to_dict("records"), CFG, table=abs_file)

    # BERTopic's UMAP and HDBSCAN are order-sensitive in the same way
    # cluster_papers.py's are, and the topic numbering feeds the label file, so
    # the fit runs in canonical identifier order and the assignments are put
    # back into table order afterwards.
    order = paper_identity.CanonicalOrder(
        df[paper_identity.ID_COLUMN]
        if paper_identity.ID_COLUMN in df.columns and not align else [])
    if order.usable:
        print(f"  fitting in canonical {paper_identity.ID_COLUMN} order")
    else:
        for problem in align:
            print(f"  warning: {problem}")
        print(f"  warning: {abs_file} carries no verified "
              f"{paper_identity.ID_COLUMN} — topics fall back to row order, so "
              "they depend on the order the corpus was ingested in; run "
              "migrate_identity.py to attach identifiers")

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
    with open(labels_file, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    print(f"\nWritten {labels_file}")

    # Merge into clusters CSV
    if pd.io.common.file_exists(CLUSTERS_FILE):
        clusters_table = CLUSTERS_FILE
    else:
        clusters_table = INDEX_FILE
    clusters_df = pd.read_csv(clusters_table, dtype=ID_DTYPE)

    # Carry identity through, so the topic column lands on the paper it belongs
    # to rather than on a row number.
    clusters_df, how, problems = paper_identity.ensure_frame_identity(
        clusters_df, CFG, table=clusters_table)
    if how not in (None, "present"):
        print(f"  attached {paper_identity.ID_COLUMN} from {how}")

    ID = paper_identity.ID_COLUMN
    can_join = (not problems and not align
                and ID in clusters_df.columns and ID in df.columns)

    if can_join:
        # Join on the identifier, not on position: the abstracts table and the
        # cluster table are two files, and a row count that happens to agree is
        # not evidence that row i of one is row i of the other.
        by_id = dict(zip((str(v).strip() for v in df[ID]), topics))
        target = [str(v).strip() for v in clusters_df[ID]]
        unknown = [pid for pid in target if pid not in by_id]
        if unknown:
            corpus_config.fail(
                f"{len(unknown)} of {len(target)} papers in {clusters_table} "
                f"have no topic assignment (first: {unknown[0]!r}) — it and "
                f"{abs_file} describe different corpora; re-run the pipeline "
                "from ingest")
        clusters_df[cluster_col] = [by_id[pid] for pid in target]
    else:
        for problem in problems:
            print(f"  warning: {problem}")
        if len(clusters_df) != len(topics):
            corpus_config.fail(
                f"{clusters_table} has {len(clusters_df)} rows but {abs_file} "
                f"produced {len(topics)} topic assignments — the two tables "
                "describe different corpora; re-run the pipeline from ingest")
        print(f"  warning: no verified {ID} on both sides — merging "
              f"{cluster_col} by row position, as before identity existed")
        clusters_df[cluster_col] = topics

    clusters_df.to_csv(CLUSTERS_FILE, index=False)
    print(f"Written {CLUSTERS_FILE}  (added {cluster_col} column)")


if __name__ == "__main__":
    main()
