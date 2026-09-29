"""
Pre-computed 2-D node positions for the interactive graph.

The viewer lays its graph out in the browser: vis.js is handed nodes and edges
and runs a force simulation until it settles.  At the reference corpus's 704
papers that is a second or two.  At ten thousand it is not a wait, it is a page
that never becomes interactive — which a smaller file alone does not fix.

So above a size gate the layout is computed here, once, and shipped with the
page.  The recipe is ``export_gephi.py``'s, unchanged: UMAP to two components
in cosine space with a fixed ``random_state``.  That is a dependency the
pipeline already carries (``umap-learn``, used by ``cluster_papers.py`` and
``topic_model.py``), so nothing new is installed and nothing runs on a GPU.

Two properties matter as much as the positions themselves:

* **The layout runs in** :class:`paper_identity.CanonicalOrder`.  UMAP's kNN
  graph and its SGD both depend on the order rows arrive in, so laying the
  corpus out in table order would make a paper's position a function of its row
  — the positional identity the framework exists to remove.  The array is
  permuted into identifier order, laid out, and the coordinates permuted back,
  so nothing on disk is reordered.
* **The cache is keyed by identifier.**  It is a ``paper_id,x,y`` CSV, so a
  re-ingest that moves papers around does not silently attach one paper's
  position to another: coordinates are looked up by identifier, and a cache
  that does not cover exactly this corpus is recomputed and rewritten.

CPU-only.  ``umap`` is imported inside :func:`compute_coordinates` rather than
at module import, because importing it costs seconds of numba compilation that
a cache hit should not have to pay.

Usage:
    uv run python3 -m corpus_network.graph_layout                  # semantic space
    uv run python3 -m corpus_network.graph_layout --space lexical
    uv run python3 -m corpus_network.graph_layout --config other_corpus.toml
"""
from __future__ import annotations

import argparse
import csv
import math
import os

import numpy as np

from corpus_network import corpus_config
from corpus_network import paper_identity

__all__ = [
    "LAYOUT_ARTIFACTS",
    "LAYOUT_FIELDS",
    "coordinates",
    "compute_coordinates",
    "fallback_coordinates",
    "is_fallback",
    "layout_path",
    "read_cache",
    "usable_ids",
    "scale_coordinates",
    "write_cache",
]

#: Representation space → the artifact key its layout cache is written under.
#: One key per space, exactly as the topic labels are, so two spaces' layouts
#: cannot collide and a corpus can override either independently.
LAYOUT_ARTIFACTS = {
    "semantic": "layout_semantic",
    "finetuned": "layout_finetuned",
    "lexical": "layout_lexical",
}

#: A ``how`` beginning with this did not come from UMAP.  A ring is a stated
#: degradation, not a layout, so it is never written to the cache: freezing one
#: on disk would make a transient failure permanent and later runs would report
#: a cache hit with nothing saying what is in it.
FALLBACK = "ring"

#: The cache schema.  Identity first: the row order of this file is not what
#: makes it usable, the identifiers in it are.
LAYOUT_FIELDS = [paper_identity.ID_COLUMN, "x", "y"]


def is_fallback(how: str) -> bool:
    """Whether ``how`` names a degraded layout rather than a computed one."""
    return str(how).startswith(FALLBACK)


def layout_path(cfg, space: str) -> str:
    """Where ``space``'s layout cache lives."""
    if space not in LAYOUT_ARTIFACTS:
        raise corpus_config.ConfigError(
            f"unknown representation space '{space}' (known spaces: "
            + ", ".join(LAYOUT_ARTIFACTS) + ")")
    return cfg.artifact(LAYOUT_ARTIFACTS[space])


# ── the cache ────────────────────────────────────────────────────────────────

def usable_ids(paper_ids) -> bool:
    """Whether these identifiers can key a cache: present, and unique.

    A corpus with blanks or collisions still gets a layout — it just gets no
    cache, because a cache keyed by nothing would have to be thrown away on
    every read anyway.
    """
    ids = [str(pid or "").strip() for pid in paper_ids]
    return bool(ids) and all(ids) and len(set(ids)) == len(ids)


def read_cache(path: str, paper_ids) -> np.ndarray | None:
    """Coordinates for ``paper_ids`` from the cache at ``path``, or None.

    None means "recompute": the file is absent, unreadable, holds a coordinate
    that is not a number, names an identifier twice, or does not cover exactly
    the identifiers this corpus holds.  Coverage is checked by identifier and
    not by row, so a cache written before a re-ingest reordered the corpus is
    still a hit — every paper simply gets its own position back.
    """
    if not usable_ids(paper_ids):
        return None                      # no usable identity: cannot key a cache
    ids = [str(pid or "").strip() for pid in paper_ids]
    if not os.path.exists(path):
        return None
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None

    cached: dict[str, tuple[float, float]] = {}
    for row in rows:
        pid = str(row.get(paper_identity.ID_COLUMN) or "").strip()
        if not pid or pid in cached:
            return None
        try:
            x, y = float(row["x"]), float(row["y"])
        except (KeyError, TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        cached[pid] = (x, y)

    if set(cached) != set(ids):
        return None
    return np.asarray([cached[pid] for pid in ids], dtype=np.float64)


def write_cache(path: str, paper_ids, coords) -> str:
    """Write ``paper_id,x,y``, atomically, so a reader never sees half a cache."""
    coords = np.asarray(coords, dtype=np.float64)
    ids = [str(pid or "").strip() for pid in paper_ids]
    if len(ids) != len(coords):
        raise ValueError(f"{len(ids)} identifiers but {len(coords)} coordinates")
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LAYOUT_FIELDS)
        writer.writeheader()
        for pid, (x, y) in zip(ids, coords.tolist()):
            writer.writerow({paper_identity.ID_COLUMN: pid,
                             "x": round(float(x), 2), "y": round(float(y), 2)})
    os.replace(tmp, path)
    return path


# ── computing a layout ───────────────────────────────────────────────────────

def scale_coordinates(coords, scale: float) -> np.ndarray:
    """Fit a layout into a ``scale`` x ``scale`` box centred on the origin.

    UMAP's output is in whatever units its embedding happened to land in; the
    viewer wants something comparable to vis.js's own spring lengths.  Both axes
    are scaled by the *same* factor, so the layout is not stretched — a degenerate
    axis (every paper on one line) simply stays flat instead of being blown up.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if coords.size == 0:
        return coords.reshape((0, 2))
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    span = float(np.max(hi - lo))
    centred = coords - (lo + hi) / 2.0
    if not math.isfinite(span) or span <= 0.0:
        return centred
    return centred * (float(scale) / span)


def fallback_coordinates(n: int, scale: float) -> np.ndarray:
    """A deterministic ring, for a corpus UMAP cannot lay out.

    Fewer than three papers, or a UMAP that raised: the page still needs a
    position for every node, and a ring is a stated, reproducible answer rather
    than a hang or a pile of nodes at the origin.
    """
    if n <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    radius = float(scale) / 2.0
    angles = np.linspace(0.0, 2.0 * math.pi, num=n, endpoint=False)
    return np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])


def compute_coordinates(embeddings, paper_ids, *, n_neighbors: int = 15,
                        min_dist: float = 0.1, seed: int = 42,
                        scale: float = 2000.0,
                        printer=print) -> tuple[np.ndarray, str]:
    """Lay ``embeddings`` out in two dimensions, in canonical order.

    Returns ``(coords, how)`` with ``coords`` in the array's own row order —
    row *i* is the position of embedding row *i* — and ``how`` naming what
    produced them, so the caller can say it out loud.
    """
    embeddings = np.asarray(embeddings)
    n = len(embeddings)
    if n < 3:
        return (fallback_coordinates(n, scale),
                f"{FALLBACK} ({n} paper(s): too few for UMAP)")

    order = paper_identity.CanonicalOrder(paper_ids)
    if not order.usable:
        printer("  warning: the corpus has no usable identifiers — the layout "
                "runs in row order, so it depends on how the corpus was ingested")
    # UMAP needs at least two neighbours and strictly fewer than N of them.
    k = max(2, min(int(n_neighbors), n - 1))
    if k != int(n_neighbors):
        printer(f"  [viewer].layout_n_neighbors {n_neighbors} clamped to {k} "
                f"for {n} papers")

    # Outside the guard below on purpose: an IdentityError here says the array
    # and the identifiers describe different corpora, which is a reason to stop
    # the run, not to draw a ring and carry on.
    ordered = order.apply(embeddings)

    try:
        import umap                                   # costly; only on a miss
        reducer = umap.UMAP(n_components=2, metric="cosine", random_state=seed,
                            n_neighbors=k, min_dist=float(min_dist))
        canonical = reducer.fit_transform(ordered)
    except Exception as exc:                          # noqa: BLE001 — see below
        # A layout is a nicety; a page with no positions is not.  Anything UMAP
        # raises (an import failure, a degenerate spectral init, a numba build)
        # degrades to the ring, with the reason stated rather than swallowed.
        printer(f"  warning: UMAP could not lay this corpus out ({exc}) — "
                "falling back to a ring layout")
        return fallback_coordinates(n, scale), f"{FALLBACK} (UMAP failed: {exc})"

    restored = order.restore([tuple(float(v) for v in row) for row in canonical])
    coords = scale_coordinates(np.asarray(restored, dtype=np.float64), scale)
    return coords, f"UMAP (n_neighbors={k}, min_dist={min_dist}, seed={seed})"


def coordinates(cfg, space: str, embeddings, paper_ids, *, cache: bool = True,
                refresh: bool = False, printer=print) -> tuple[np.ndarray, str]:
    """``space``'s 2-D positions for this corpus, from the cache or freshly laid out.

    Returns ``(coords, how)``.  A cache that does not cover exactly this
    corpus's identifiers is recomputed and rewritten — never patched, never
    partially trusted.

    ``refresh`` ignores whatever is cached and lays the corpus out again,
    rewriting the cache.  It exists because the cache is keyed by ``paper_id``
    alone: changed layout knobs and re-embedded vectors leave the identifiers
    untouched, so nothing else would invalidate it.
    """
    path = layout_path(cfg, space)
    # A cache is only ever keyed by identifier, so a corpus without usable ones
    # gets a layout but no cache — rather than a file every read would reject.
    cache = cache and usable_ids(paper_ids)
    if cache and not refresh:
        hit = read_cache(path, paper_ids)
        if hit is not None:
            printer(f"  layout read from {path} ({len(hit)} papers)")
            return hit, f"cache ({path})"

    coords, how = compute_coordinates(
        embeddings, paper_ids,
        n_neighbors=int(cfg.get("viewer.layout_n_neighbors", 15)),
        min_dist=float(cfg.get("viewer.layout_min_dist", 0.1)),
        seed=int(cfg.get("viewer.layout_random_state", 42)),
        scale=float(cfg.get("viewer.layout_scale", 2000.0)),
        printer=printer)
    if cache and is_fallback(how):
        printer(f"  not cached: {how} is a degradation, not a layout")
    elif cache:
        try:
            write_cache(path, paper_ids, coords)
            printer(f"  layout cached in {path}")
        except (OSError, ValueError) as exc:          # never fail an export here
            printer(f"  warning: could not cache the layout in {path}: {exc}")
    return coords, how


# ── standalone ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--space", default="semantic", choices=sorted(LAYOUT_ARTIFACTS),
                        help="representation space to lay out (default: semantic)")
    parser.add_argument("--force", action="store_true",
                        help="recompute and rewrite the cache even when it "
                             "covers this corpus (the cache is keyed by "
                             "paper_id alone, so changed layout knobs and "
                             "re-embedded vectors do not invalidate it)")
    args = parser.parse_args()

    cfg = corpus_config.load_or_exit()
    array_key = {"semantic": "semantic_embeddings",
                 "finetuned": "finetuned_embeddings",
                 "lexical": "lexical_embeddings"}[args.space]
    array = cfg.artifact(array_key)
    if not os.path.exists(array):
        corpus_config.fail(f"{array} not found — build the {args.space} space first")

    paper_ids, _, problem = paper_identity.paper_pages(cfg)
    if problem:
        print(f"  warning: {problem}")
    embeddings = np.load(array).astype(np.float32)
    if len(paper_ids) != len(embeddings):
        print(f"  warning: {cfg.artifact('index')} names {len(paper_ids)} papers "
              f"but {array} has {len(embeddings)} rows — laying out in row order")
        paper_ids = [""] * len(embeddings)

    print(f"Laying out {len(embeddings)} papers from {array}…")
    coords, how = coordinates(cfg, args.space, embeddings, paper_ids,
                              refresh=args.force)
    if usable_ids(paper_ids) and not is_fallback(how):
        print(f"Done → {layout_path(cfg, args.space)} ({how})")
    elif is_fallback(how):
        print(f"Done ({how}) — not cached: a ring is a degradation, not a layout")
    else:
        print(f"Done ({how}) — not cached: the corpus has no usable identifiers")


if __name__ == "__main__":
    main()
