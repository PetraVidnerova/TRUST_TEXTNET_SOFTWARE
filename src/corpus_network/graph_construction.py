"""
Similarity-graph construction that holds at ten thousand papers.

Every similarity graph in the core path used to be built the same way: take the
dense N x N cosine matrix, take its upper triangle, keep the pairs above a
threshold.  At the reference corpus's 704 papers that is invisible; at 10,000
the matrix alone is 400 MB in float32, and the two int64 ``triu_indices``
arrays and the similarity vector cut from them are another 1.2 GB.  There was
also no way to ask for a bounded number of edges at all.

This module replaces that with one row-blocked pass per strategy, so the
similarity scratch is ``min(block, N) x N`` floats rather than ``N x N``.  Note
the ``min``: with the default ``block`` of 1024 a corpus smaller than that —
the 704-paper reference corpus, for one — is still one block, and the full
product is still computed in a single matmul.  Blocking is what makes the
*large* corpus fit; it changes nothing at that size.

* :func:`threshold_edges` — every pair at or above a threshold.  A threshold
  graph is dense in *edges* by nature (the reference corpus's semantic graph is
  already 40% dense at its viewer minimum), so this bounds the *scratch*, not
  the result.
  Scratch is the float32 block plus a boolean mask of the same shape: measured
  ~52 MB at N = 10,000 with ``block = 1024``.
* :func:`knn_edges` — each row's ``k`` most similar rows, symmetrised by union
  (an edge survives if either endpoint chose it), which is what bounds the edge
  list at any corpus size.  Only strictly positive similarities are eligible
  and ``k`` is clamped to ``N-1``.  **kNN costs several times the threshold
  pass**: the float32 block, plus the ``block x N`` *int64* index array
  ``np.argpartition`` materialises before the ``[:, :kk]`` slice (twice the
  block's bytes), plus the O(k*N) edge accumulator union symmetrisation needs
  held whole before the first edge is yielded.  Measured ~260 MB at
  N = 10,000 with ``block = 1024`` and ``k = 15`` — still well under the
  ~1.4 GB the dense path wanted there, but not the ~41 MB of the block alone.
  Lower ``block`` if that matters more than speed.
* :func:`edges_for_space` / :func:`iter_edges_for_space` — the entry point the
  pipeline uses.  It resolves the strategy, the neighbour count and the block
  size from ``[spaces.<name>]``, because thresholds and strategy are per
  representation space and never global: lexical and semantic cosines live
  roughly 1.5 orders of magnitude apart.

Edges are emitted as ``(i, j, weight)`` with ``i < j`` and ascending, exactly
the compact form the viewer's pre-computed edge lists and
``cluster_papers._louvain_on_graph`` already consume.  ``i`` and ``j`` are
positions in the corpus row order — the same positions that address the
embedding arrays and the coupling matrix — so nothing here reintroduces a
row-order dependency into the analysis: clustering still routes them through
``paper_identity.CanonicalOrder``.

CPU-only, and no dependency beyond numpy and the scikit-learn already in use.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import normalize

from corpus_network import corpus_config
from corpus_network.corpus_config import ConfigError

__all__ = [
    "DEFAULT_BLOCK",
    "DEFAULT_KNN_K",
    "STRATEGIES",
    "block_for",
    "describe",
    "edges_for_space",
    "iter_edges_for_space",
    "iter_knn_edges",
    "iter_threshold_edges",
    "knn_edges",
    "knn_k_for",
    "strategy_for",
    "threshold_edges",
]

# The schema — the strategy names and the defaults — is owned by
# corpus_config, which validates a configuration at load time without having to
# import this module (and with it scikit-learn) to do so.
STRATEGY_THRESHOLD = corpus_config.STRATEGY_THRESHOLD
STRATEGY_KNN = corpus_config.STRATEGY_KNN
#: The strategies a space may select, in the order they are offered to a user.
STRATEGIES = corpus_config.GRAPH_STRATEGIES

#: Rows per pass.  The similarity scratch is ``min(block, N) x N`` floats, and
#: the strategy decides what sits on top of it — see the module docstring for
#: the measured figures (~52 MB threshold, ~260 MB kNN at N = 10,000).
DEFAULT_BLOCK = corpus_config.DEFAULT_GRAPH_BLOCK
#: Neighbours per row under the kNN strategy.
DEFAULT_KNN_K = corpus_config.DEFAULT_KNN_K


# ── row-blocked primitives ───────────────────────────────────────────────────

def _unit_rows(embeddings) -> np.ndarray:
    """L2-normalised rows, so a block of cosines is one matrix product.

    Normalising once and multiplying blocks is what ``cosine_similarity``
    itself does, minus the N x N output.  A zero row divides by a substituted
    1 rather than by its own norm, so it stays zero and scores a cosine of 0
    against everything — exactly as before.
    """
    mat = np.asarray(embeddings)
    if mat.ndim != 2:
        raise ValueError(
            f"embeddings must be a 2-D array of rows, got shape {mat.shape}")
    if mat.dtype not in (np.float32, np.float64):
        mat = mat.astype(np.float32)
    return normalize(mat, norm="l2", copy=True)


def _row_blocks(n: int, block: int):
    """(start, end) row spans covering ``range(n)``."""
    step = max(1, int(block))
    for start in range(0, n, step):
        yield start, min(start + step, n)


def _check_block(block) -> int:
    if isinstance(block, bool) or not isinstance(block, (int, np.integer)):
        raise ValueError(f"block must be a positive integer, not {block!r}")
    if int(block) < 1:
        raise ValueError(f"block must be at least 1, not {block!r}")
    return int(block)


def iter_threshold_edges(embeddings, threshold, block: int = DEFAULT_BLOCK):
    """Yield ``(i, j, weight)`` for every pair with cosine >= ``threshold``.

    One row block at a time, and only the columns at or after the block's first
    row, so the similarity scratch is ``min(block, N) x N`` rather than the
    dense matrix and its two N x N index arrays.  (When ``block >= N`` that
    minimum *is* N, and the whole product is computed at once — as it is for
    the 704-paper reference corpus at the default block.)  Pairs come out in
    the same order the dense upper triangle gave them: ``i`` ascending, then
    ``j``.

    Not a generator itself: ``block`` is checked here, at the call, so a bad
    one is refused before any work rather than at the first ``next()``.
    """
    block = _check_block(block)
    return _threshold_edge_stream(embeddings, threshold, block)


def _threshold_edge_stream(embeddings, threshold, block: int):
    n = len(embeddings)
    if n < 2:                      # a corpus of 0 or 1 paper has no pairs
        return
    unit = _unit_rows(embeddings)
    thr = float(threshold)
    for start, end in _row_blocks(n, block):
        # Columns before `start` belong to an earlier block's rows, and within
        # the block only j > i is kept, so every pair is emitted exactly once.
        sims = unit[start:end] @ unit[start:].T
        rows, cols = np.nonzero(sims >= thr)
        keep = cols > rows
        rows, cols = rows[keep], cols[keep]
        weights = sims[rows, cols]
        for r, c, w in zip(rows.tolist(), cols.tolist(), weights.tolist()):
            yield start + r, start + c, float(w)
        del sims


def threshold_edges(embeddings, threshold, block: int = DEFAULT_BLOCK) -> list:
    """:func:`iter_threshold_edges` as a list."""
    return list(iter_threshold_edges(embeddings, threshold, block=block))


def iter_knn_edges(embeddings, k, block: int = DEFAULT_BLOCK):
    """Yield ``(i, j, weight)`` for the union-symmetrised k-nearest graph.

    Each row proposes its ``k`` most similar other rows and an edge survives if
    *either* endpoint proposed it — the union symmetrisation
    ``compare_knn.knn_graph`` established, along with eligibility restricted to
    strictly positive similarities (so an orthogonal pair is never an edge even
    when it lands in a row's top ``k``) and ``k`` clamped to ``N-1`` (so a ``k``
    larger than the corpus simply links every node).  At most ``k * N`` edges
    result.

    One deliberate difference from that function: it leaves the diagonal at 0
    and discards a self-entry afterwards, which costs a row one of its ``k``
    slots whenever its own 0 outranks a genuine neighbour.  Here the diagonal is
    excluded outright, so every row really does propose ``k`` other rows.

    Scratch is heavier than the threshold pass: see the module docstring.

    Not a generator itself: ``k`` and ``block`` are checked here, at the call,
    so a bad one is refused before any work rather than at the first ``next()``.
    """
    block = _check_block(block)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"k must be a positive integer, not {k!r}")
    if int(k) < 1:
        raise ValueError(f"k must be at least 1, not {k!r}")
    return _knn_edge_stream(embeddings, k, block)


def _knn_edge_stream(embeddings, k, block: int):
    n = len(embeddings)
    if n < 2:
        return
    kk = min(int(k), n - 1)
    unit = _unit_rows(embeddings)
    edges: dict[tuple[int, int], float] = {}
    for start, end in _row_blocks(n, block):
        sims = unit[start:end] @ unit.T
        # Negated in place — argpartition takes the *smallest* k, and a second
        # block-sized copy is exactly what this module exists to avoid.
        np.negative(sims, out=sims)
        # A row is not its own neighbour: +inf (i.e. similarity -inf) takes it
        # out of the top k without spending one of the k slots on it.
        sims[np.arange(end - start), np.arange(start, end)] = np.inf
        part = np.argpartition(sims, kth=kk - 1, axis=1)[:, :kk]
        for r in range(end - start):
            i = start + r
            row = sims[r]
            for j in part[r].tolist():
                w = -float(row[j])
                if not (w > 0.0):          # zero, negative or -inf: no edge
                    continue
                pair = (i, j) if i < j else (j, i)
                # Both endpoints may propose the pair, from different blocks,
                # with weights differing in the last bits.  Take the larger, so
                # the weight is a function of the pair and not of write order.
                edges[pair] = max(w, edges.get(pair, w))
        del sims
    for (i, j) in sorted(edges):
        yield i, j, edges[(i, j)]


def knn_edges(embeddings, k, block: int = DEFAULT_BLOCK) -> list:
    """:func:`iter_knn_edges` as a list."""
    return list(iter_knn_edges(embeddings, k, block=block))


# ── configuration-resolved entry point ───────────────────────────────────────

def _check_space(cfg, space: str) -> str:
    if space not in corpus_config.SPACE_NAMES:
        raise ConfigError(
            f"unknown representation space '{space}' (known spaces: "
            + ", ".join(corpus_config.SPACE_NAMES) + ")")
    return space


def strategy_for(cfg, space: str) -> str:
    """The graph-construction strategy ``[spaces.<space>].strategy`` selects."""
    _check_space(cfg, space)
    value = cfg.get(f"spaces.{space}.strategy", STRATEGY_THRESHOLD)
    return corpus_config.check_strategy(value, f"spaces.{space}.strategy")


def knn_k_for(cfg, space: str) -> int:
    """Neighbours per row for ``space`` under the kNN strategy."""
    _check_space(cfg, space)
    return corpus_config.check_positive_int(
        cfg.get(f"spaces.{space}.knn_k", DEFAULT_KNN_K),
        f"spaces.{space}.knn_k")


def block_for(cfg, space: str) -> int:
    """Rows per pass for ``space`` — similarity scratch is min(block, N) x N."""
    _check_space(cfg, space)
    return corpus_config.check_positive_int(
        cfg.get(f"spaces.{space}.block", DEFAULT_BLOCK),
        f"spaces.{space}.block")


def _threshold_for(cfg, space: str, threshold) -> float:
    """The threshold to use: the caller's if it supplied one, else the space's.

    The exporter precomputes at its ``viewer_min`` and the clusterer at its
    ``threshold``; both are per space, and both are passed in rather than
    re-derived here, so there is exactly one place each is read from.
    """
    if threshold is not None:
        return float(threshold)
    return float(cfg.get(f"spaces.{space}.threshold", 0.0))


def describe(cfg, space: str, threshold=None) -> str:
    """One-line description of how ``space``'s edges will be built, for logs."""
    strategy = strategy_for(cfg, space)
    if strategy == STRATEGY_KNN:
        return f"kNN, k={knn_k_for(cfg, space)}"
    return f"threshold >= {_threshold_for(cfg, space, threshold)}"


def iter_edges_for_space(cfg, space: str, embeddings, threshold=None,
                         block: int | None = None):
    """Yield ``(i, j, weight)`` for ``space``, however its configuration asks.

    ``threshold`` overrides ``[spaces.<space>].threshold`` — the viewer
    precomputes at ``viewer_min`` instead — and is ignored under the kNN
    strategy, which is bounded by ``knn_k`` rather than by a cut-off.

    Configuration is validated before any work starts, so a bad ``strategy``,
    ``knn_k`` or ``block`` is refused rather than discovered mid-pass.
    """
    strategy = strategy_for(cfg, space)
    blk = _check_block(block) if block is not None else block_for(cfg, space)
    if strategy == STRATEGY_KNN:
        return iter_knn_edges(embeddings, knn_k_for(cfg, space), block=blk)
    return iter_threshold_edges(
        embeddings, _threshold_for(cfg, space, threshold), block=blk)


def edges_for_space(cfg, space: str, embeddings, threshold=None,
                    block: int | None = None) -> list:
    """:func:`iter_edges_for_space` as a list."""
    return list(iter_edges_for_space(cfg, space, embeddings,
                                     threshold=threshold, block=block))
