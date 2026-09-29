"""
Generate TF-IDF (lexical) embeddings for the configured corpus.
Input:  title + abstract per row of the enriched corpus CSV (falling back to the
        canonical CSV when the OpenAlex enrichment has not been run)
Output: embeddings saved as .npy (shape: N x V) + index CSV mapping row → entry

This is a lexical counterpart to embed_specter2.py: instead of contextual
SPECTER2 vectors it produces sparse-bag-of-words TF-IDF vectors, densified and
L2-normalised so cosine similarity = dot product (matching the convention used
by the SPECTER2 embedding graphs). Row order matches the semantic index, so the
output drops straight into the clustering / comparison / viewer machinery as a
third graph type alongside the original and fine-tuned SPECTER2 graphs.

Defaults for the vectoriser come from [spaces.lexical] in the corpus
configuration; the command-line flags override them for a single run.

Use --index-only to (re)write just the index CSV from the corpus table: it is a
projection of those rows, so no array is read or written. An index already on
disk is verified row-for-row on title and DOI first and the run stops on any
mismatch, because the array beside it is addressed by row order.

Usage:
    uv run python3 -m corpus_network.embed_tfidf
    uv run python3 -m corpus_network.embed_tfidf --max-features 20000 --ngram-max 2
    uv run python3 -m corpus_network.embed_tfidf --index-only
    uv run python3 -m corpus_network.embed_tfidf --config other_corpus.toml
"""
import argparse
import numpy as np

from corpus_network import alignment
from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

OUTPUT_NPY = CFG.artifact("lexical_embeddings")
OUTPUT_IDX = CFG.artifact("lexical_index")


def load_rows():
    """The corpus table to embed — one rule, shared with embed_specter2.py."""
    try:
        rows, path = paper_identity.corpus_rows(CFG)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))
    print(f"Loading entries from {path}…")
    print(f"  {len(rows)} entries loaded")
    return rows, path


def write_index(rows, *, verify):
    """Write the index CSV: row_index → paper_id → entry metadata.

    Same schema and same rule as the semantic index — the two are
    interchangeable by design. ``verify`` only on the --index-only path, where
    the array is not rewritten alongside it.
    """
    try:
        return paper_identity.build_index(OUTPUT_IDX, rows, verify=verify)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(ap)
    ap.add_argument("--max-features", type=int,
                    default=int(CFG.get("spaces.lexical.max_features", 20000)),
                    help="Cap on vocabulary size (most frequent terms kept). "
                         "Keeps the dense .npy a reasonable size (default 20000)")
    ap.add_argument("--ngram-max", type=int,
                    default=int(CFG.get("spaces.lexical.ngram_max", 2)),
                    help="Max n-gram length; 1=unigrams, 2=uni+bigrams (default 2)")
    ap.add_argument("--min-df", type=int,
                    default=int(CFG.get("spaces.lexical.min_df", 2)),
                    help="Ignore terms appearing in fewer than this many docs (default 2)")
    ap.add_argument("--index-only", action="store_true",
                    help=f"rebuild {OUTPUT_IDX} from the corpus table and stop: "
                         "no embedding array is read or written")
    args = ap.parse_args()

    CFG.ensure_output_dir()
    rows, source = load_rows()

    if args.index_only:
        # No array is written, so no build record is either.
        rebuilt = write_index(rows, verify=True)
        print(f"Written {OUTPUT_IDX} — {len(rebuilt)} rows, "
              "no embedding array touched")
        return

    # Same text SPECTER2 sees: title + abstract (here joined with a space, since
    # TF-IDF is order-insensitive and has no SEP token).
    texts = [
        ((row.get("title") or "") + " " + (row.get("abstract") or "")).strip()
        for row in rows
    ]
    n_empty = sum(1 for t in texts if not t)
    print(f"  {n_empty} entries with empty title+abstract")

    # Write index CSV (identical schema to the semantic index, for interchangeability)
    write_index(rows, verify=False)

    from sklearn.feature_extraction.text import TfidfVectorizer

    print(f"Fitting TF-IDF (max_features={args.max_features}, "
          f"ngram_range=(1,{args.ngram_max}), min_df={args.min_df})…")
    vec = TfidfVectorizer(
        stop_words="english",
        lowercase=True,
        ngram_range=(1, args.ngram_max),
        min_df=args.min_df,
        max_features=args.max_features,
        sublinear_tf=True,   # 1 + log(tf), dampens long abstracts
        norm="l2",           # L2-normalised → cosine similarity == dot product
    )
    mat = vec.fit_transform(texts).toarray().astype(np.float32)
    # The old record goes before the array is replaced, and the new one is
    # written after it in this same run: a run that dies in between leaves an
    # unrecorded array, which the guard refuses, never a new array beside an
    # old record.
    alignment.discard_build_record(CFG, "lexical_embeddings")
    np.save(OUTPUT_NPY, mat)
    record = alignment.write_build_record(
        CFG, "lexical_embeddings",
        [row.get(paper_identity.ID_COLUMN) for row in rows], source=source)

    print(f"\nDone. Embeddings shape: {mat.shape}")
    print(f"  {OUTPUT_NPY}  — float32 array, one L2-normalised TF-IDF row per entry")
    print(f"  {OUTPUT_IDX} — index mapping row number to entry metadata")
    print(f"  {record} — build record: the {paper_identity.ID_COLUMN} sequence "
          "the array was built from")


if __name__ == "__main__":
    main()
