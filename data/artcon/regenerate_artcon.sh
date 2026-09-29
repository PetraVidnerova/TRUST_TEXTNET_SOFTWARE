#!/usr/bin/env bash
# ARTCON-local: the reference corpus's tail-end rerun, after
# finetune_specter2.py has produced a new adapter (see artcon.toml beside this
# script).  Re-clusters with the fine-tuned vectors, rebuilds the lexical space,
# re-topics, and regenerates the paper pages, graph.html and the multi-space
# comparison.
#
# Stop at the first stage that fails: a later stage must never run on the
# outputs of one that was refused.
set -euo pipefail

# Run from the repository root, whatever the caller's working directory: the
# configuration and scripts/ are named relative to it.
cd "$(dirname "$0")/../.."

# 1. Re-cluster with fine-tuned embeddings
uv run python3 -m corpus_network.cluster_papers --method embeddings_ft --config data/artcon/artcon.toml
uv run python3 -m corpus_network.cluster_papers --method louvain_embeddings_ft --config data/artcon/artcon.toml

# 2. Re-run BERTopic with fine-tuned embeddings
uv run python3 -m corpus_network.topic_model --ft --config data/artcon/artcon.toml

# 3. Build TF-IDF (lexical) graph and cluster it
uv run python3 -m corpus_network.embed_tfidf --config data/artcon/artcon.toml
uv run python3 -m corpus_network.cluster_papers --method tfidf --config data/artcon/artcon.toml
uv run python3 -m corpus_network.cluster_papers --method louvain_tfidf --config data/artcon/artcon.toml
uv run python3 -m corpus_network.topic_model --tfidf --config data/artcon/artcon.toml

# 4. Regenerate paper pages
uv run python3 -m corpus_network.export_paper_pages --config data/artcon/artcon.toml

# 5. Regenerate the graph HTML and the multi-graph comparison
uv run python3 -m corpus_network.export_html --config data/artcon/artcon.toml
uv run python3 scripts/compare_three_graphs.py --config data/artcon/artcon.toml
