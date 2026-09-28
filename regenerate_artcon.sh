#!/usr/bin/env bash
# ARTCON-local: the reference corpus's tail-end rerun, after
# finetune_specter2.py has produced a new adapter (see artcon.toml).  Re-clusters
# with the fine-tuned vectors, rebuilds the lexical space, re-topics, and
# regenerates the paper pages, graph.html and the multi-space comparison.
#
# Stop at the first stage that fails: a later stage must never run on the
# outputs of one that was refused.
set -euo pipefail

# 1. Re-cluster with fine-tuned embeddings
uv run python3 cluster_papers.py --method embeddings_ft --config artcon.toml
uv run python3 cluster_papers.py --method louvain_embeddings_ft --config artcon.toml

# 2. Re-run BERTopic with fine-tuned embeddings
uv run python3 topic_model.py --ft --config artcon.toml

# 3. Build TF-IDF (lexical) graph and cluster it
uv run python3 embed_tfidf.py --config artcon.toml
uv run python3 cluster_papers.py --method tfidf --config artcon.toml
uv run python3 cluster_papers.py --method louvain_tfidf --config artcon.toml
uv run python3 topic_model.py --tfidf --config artcon.toml

# 4. Regenerate paper pages
uv run python3 export_paper_pages.py --config artcon.toml

# 5. Regenerate the graph HTML and the multi-graph comparison
uv run python3 export_html.py --config artcon.toml
uv run python3 compare_three_graphs.py --config artcon.toml