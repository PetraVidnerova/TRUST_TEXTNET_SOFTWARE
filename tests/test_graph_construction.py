"""
Tests for scalable similarity-graph construction.

Covers the I/O and edge-case matrix of story 4 on synthetic arrays only: no
model is loaded, no request is made, and no ARTCON artifact is read or written
— every array here is built in memory from a seeded RNG.

Run with:
    uv run python3 -m pytest test_graph_construction.py
"""
import subprocess
import sys
import textwrap
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from launch import command
from corpus_network import corpus_config
from corpus_network import graph_construction as gc
from corpus_network.corpus_config import ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent

MINIMAL_CONFIG = """
[corpus]
name = "Synthetic"

[source]
path = "synthetic.csv"

[source.fields]
key      = "Key"
authors  = "Author"
year     = "Publication Year"
title    = "Title"
journal  = "Publication Title"
volume   = "Volume"
issue    = "Issue"
pages    = "Pages"
doi      = "DOI"
url      = "Url"
abstract = "Abstract Note"
"""


def write_config(root: Path, extra: str = "") -> Path:
    path = root / "corpus.toml"
    path.write_text(MINIMAL_CONFIG + textwrap.dedent(extra), encoding="utf-8")
    return path


def rows(n, d=24, seed=0):
    """A synthetic embedding array: n rows of d dimensions, reproducibly."""
    return np.random.default_rng(seed).normal(size=(n, d)).astype(np.float32)


def dense_edges(embeddings, threshold):
    """The path this story replaces: dense N x N cosine, upper triangle, cut.

    Kept here as the oracle the blocked path is proved against — it is only
    ever called on arrays small enough for it.
    """
    sim = cosine_similarity(embeddings)
    i_idx, j_idx = np.triu_indices(len(embeddings), k=1)
    sims = sim[i_idx, j_idx]
    mask = sims >= threshold
    return [(int(i), int(j), float(w))
            for i, j, w in zip(i_idx[mask], j_idx[mask], sims[mask])]


def pairs(edges):
    return {(i, j) for i, j, _ in edges}


def report_borderline(dense, blocked, threshold, tol=1e-6):
    """Describe the pairs the two paths disagree on, never drop them silently.

    Reassociating a float32 dot product moves a cosine by ~1e-7, so a pair
    sitting exactly on the threshold can fall either side of it depending on
    how the sum was blocked.  Those are the only differences allowed, and they
    are named — with their distance from the cut — rather than tolerated.
    """
    dense_map = {(i, j): w for i, j, w in dense}
    blocked_map = {(i, j): w for i, j, w in blocked}
    differing = set(dense_map) ^ set(blocked_map)
    lines, hard = [], []
    for pair in sorted(differing):
        w = dense_map.get(pair, blocked_map.get(pair))
        side = "dense only" if pair in dense_map else "blocked only"
        lines.append(f"    {pair} weight {w!r} "
                     f"({abs(w - threshold):.2e} from the {threshold} cut, {side})")
        if abs(w - threshold) > tol:
            hard.append(pair)
    return lines, hard


# ── the two strategies ───────────────────────────────────────────────────────

def test_threshold_edges_are_exactly_the_pairs_at_or_above_it():
    """Threshold, any space: exactly the pairs at or above it, i < j."""
    emb = rows(60, seed=1)
    for threshold in (-0.5, 0.0, 0.2, 0.6):
        got = gc.threshold_edges(emb, threshold, block=7)
        expected = dense_edges(emb, threshold)
        lines, hard = report_borderline(expected, got, threshold)
        assert not hard, "edges differ away from the threshold:\n" + "\n".join(lines)
        assert [(i, j) for i, j, _ in got] == sorted(pairs(got)), \
            "edges must come out in ascending (i, j) order"
        assert all(i < j for i, j, _ in got)
        for i, j, w in got:
            assert w >= threshold


def test_threshold_edges_carry_the_cosine_as_weight():
    emb = rows(40, seed=2)
    expected = {(i, j): w for i, j, w in dense_edges(emb, 0.3)}
    for i, j, w in gc.threshold_edges(emb, 0.3, block=9):
        assert w == pytest.approx(expected[(i, j)], abs=1e-6)


def test_knn_is_bounded_symmetric_and_self_free():
    """kNN: <= k*N edges, union-symmetrised, no self-edge."""
    emb = rows(80, seed=3)
    k, n = 5, len(emb)
    edges = gc.knn_edges(emb, k, block=11)
    assert len(edges) <= k * n
    assert all(i < j for i, j, _ in edges)
    assert not any(i == j for i, j, _ in edges)

    # Union: an edge survives if either endpoint chose it.  Rebuild each row's
    # own top-k from the dense matrix and check the union is what came out.
    sim = cosine_similarity(emb)
    np.fill_diagonal(sim, -np.inf)
    expected = set()
    for i in range(n):
        for j in np.argpartition(-sim[i], kth=k - 1)[:k]:
            if sim[i][j] > 0.0:
                expected.add((min(i, int(j)), max(i, int(j))))
    assert pairs(edges) == expected


def test_knn_k_at_least_n_links_every_node():
    """k >= N: k clamped to N-1; every node linked."""
    n = 12
    # All-positive rows, so every pair is an eligible neighbour.
    emb = np.abs(rows(n, d=8, seed=4)) + 0.1
    edges = gc.knn_edges(emb, 50, block=5)
    assert len(edges) == n * (n - 1) // 2, "k clamped to N-1 links every pair"
    linked = {i for i, _, _ in edges} | {j for _, j, _ in edges}
    assert linked == set(range(n))


def test_knn_never_makes_an_edge_of_a_zero_similarity_pair():
    """Orthogonal rows are not neighbours, even when they are in the top k."""
    # Four mutually orthogonal rows: every off-diagonal cosine is exactly 0,
    # so k = 3 would otherwise pick all of them.
    emb = np.eye(4, dtype=np.float32)
    assert gc.knn_edges(emb, 3, block=2) == []
    # One duplicated direction gives the single pair that is genuinely similar.
    emb = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    assert pairs(gc.knn_edges(emb, 3, block=3)) == {(0, 1)}


# ── blocking ─────────────────────────────────────────────────────────────────

def test_block_larger_than_n_is_one_block_and_changes_nothing():
    """Block 4096 over 704 rows: one block, identical edges to a small block."""
    emb = rows(704, d=16, seed=5)
    one_block = gc.threshold_edges(emb, 0.5, block=4096)
    assert one_block == gc.threshold_edges(emb, 0.5, block=len(emb))
    small = gc.threshold_edges(emb, 0.5, block=64)
    lines, hard = report_borderline(one_block, small, 0.5)
    assert not hard, "block size changed an edge away from the cut:\n" + "\n".join(lines)
    assert pairs(gc.knn_edges(emb, 6, block=4096)) == pairs(gc.knn_edges(emb, 6, block=64))


@pytest.mark.parametrize("block", [1, 2, 3, 5, 13, 1024])
def test_every_block_size_gives_the_dense_path_s_edges(block):
    emb = rows(50, d=12, seed=6)
    expected = dense_edges(emb, 0.25)
    lines, hard = report_borderline(expected, gc.threshold_edges(emb, 0.25, block=block),
                                    0.25)
    assert not hard, f"block={block} diverged from the dense path:\n" + "\n".join(lines)


def test_a_corpus_of_zero_or_one_paper_has_no_edges():
    for n in (0, 1):
        emb = np.zeros((n, 5), dtype=np.float32)
        assert gc.threshold_edges(emb, 0.0, block=4) == []
        assert gc.knn_edges(emb, 3, block=4) == []


def test_a_bad_block_is_refused_before_any_work():
    """Refused at the call, not at the first next() — so the iter_* entry
    points, which return a generator, must check before returning it."""
    emb = rows(10, seed=7)
    for bad in (0, -1, "big", 2.5, True):
        with pytest.raises(ValueError):
            gc.threshold_edges(emb, 0.5, block=bad)
        with pytest.raises(ValueError):
            gc.knn_edges(emb, 3, block=bad)
        with pytest.raises(ValueError):
            gc.iter_threshold_edges(emb, 0.5, block=bad)
        with pytest.raises(ValueError):
            gc.iter_knn_edges(emb, 3, block=bad)


def test_a_bad_k_is_refused_before_any_work():
    emb = rows(10, seed=7)
    for bad in (0, -2, "five", 2.5, True):
        with pytest.raises(ValueError):
            gc.knn_edges(emb, bad, block=4)
        with pytest.raises(ValueError):
            gc.iter_knn_edges(emb, bad, block=4)


def test_knn_weights_are_the_cosine():
    """The kNN pass negates its block in place and recovers the weight as
    -row[j], and when both endpoints propose a pair the larger candidate wins
    rather than whichever block wrote last — so the weights need pinning."""
    emb = rows(60, d=16, seed=13)
    sim = cosine_similarity(emb)
    small = {(i, j): w for i, j, w in gc.knn_edges(emb, 4, block=7)}
    assert small, "no edges to check"
    for (i, j), w in small.items():
        assert w == pytest.approx(float(sim[i][j]), abs=1e-6)
    # Same edges, same weights, whether the corpus is one block or nine — to
    # within the last bits a blocked float32 product moves the cosine by.
    one_block = {(i, j): w for i, j, w in gc.knn_edges(emb, 4, block=4096)}
    assert set(one_block) == set(small)
    for pair, w in one_block.items():
        assert w == pytest.approx(small[pair], abs=1e-6)


# ── memory ───────────────────────────────────────────────────────────────────

# N = 10,000 is the corpus size the SPEC targets.  The dense path would allocate
# a 10,000 x 10,000 float32 matrix (400 MB), two int64 triu_indices arrays
# (800 MB) and the similarity vector cut from them (200 MB) — about 1.4 GB.
BIG_N = 10_000

# Bounds for the *shipped* defaults — block = 1024, knn_k = 15 — because that
# is the regime the story's claim is about.  Threshold pays for the float32
# block and a boolean mask of the same shape (~52 MB measured); kNN pays for
# the block, the block x N int64 array argpartition materialises before the
# [:, :kk] slice, and the whole O(k*N) accumulator (~260 MB measured).  Both
# stay under the dense matrix, which is the point.
MEMORY_BOUND_MB = {"threshold": 120, "knn": 330}


@pytest.mark.parametrize("strategy", ["threshold", "knn"])
def test_ten_thousand_rows_never_allocates_an_n_by_n_array(strategy, tmp_path):
    write_config(tmp_path)                          # the shipped defaults
    cfg = load_config(cwd=tmp_path)
    space = "semantic" if strategy == "threshold" else "lexical"
    if strategy == "knn":
        write_config(tmp_path, '[spaces.lexical]\nstrategy = "knn"\n')
        cfg = load_config(cwd=tmp_path)
    assert gc.block_for(cfg, space) == gc.DEFAULT_BLOCK == 1024
    assert gc.knn_k_for(cfg, space) == gc.DEFAULT_KNN_K == 15

    emb = rows(BIG_N, d=32, seed=8)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        # The threshold is handed in exactly as the exporter hands in its
        # viewer_min; it is high enough that the edge list is not what is
        # measured, low enough that edges are really emitted at this size.
        edges = gc.edges_for_space(cfg, space, emb, threshold=0.65)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    dense_bytes = BIG_N * BIG_N * 4
    assert peak < dense_bytes, (
        f"{strategy} peaked at {peak / 1e6:.0f} MB — an {BIG_N} x {BIG_N} "
        f"float32 matrix is {dense_bytes / 1e6:.0f} MB, so one was allocated")
    bound = MEMORY_BOUND_MB[strategy]
    assert peak < bound * 1e6, (
        f"{strategy} peaked at {peak / 1e6:.0f} MB, above the {bound} MB this "
        f"story states for the shipped default block={gc.DEFAULT_BLOCK}")
    assert edges, "the strategy emitted nothing, so nothing was measured"
    assert all(i < j for i, j, _ in edges)


def test_knn_bounds_the_edge_count_at_ten_thousand_rows():
    """strategy = knn, k = 15: every node has an edge, at most k * N of them."""
    n, k = 2000, 15
    # Shifted positive rows, so every cosine is positive and every node has a
    # genuine neighbour — the regime a real embedding space is in.
    emb = rows(n, d=32, seed=9) + 3.0
    edges = gc.knn_edges(emb, k, block=256)
    assert len(edges) <= k * n
    linked = {i for i, _, _ in edges} | {j for _, j, _ in edges}
    assert linked == set(range(n)), "every node has at least one edge"


# ── configuration ────────────────────────────────────────────────────────────

def test_defaults_reproduce_todays_threshold_graphs(tmp_path):
    """Unconfigured, every space still builds the graph it built before."""
    write_config(tmp_path)
    cfg = load_config(cwd=tmp_path)
    emb = rows(120, d=16, seed=10)
    for space in corpus_config.SPACE_NAMES:
        assert gc.strategy_for(cfg, space) == "threshold"
        assert gc.block_for(cfg, space) == gc.DEFAULT_BLOCK
        assert gc.knn_k_for(cfg, space) == gc.DEFAULT_KNN_K
        threshold = float(cfg.get(f"spaces.{space}.threshold"))
        got = gc.edges_for_space(cfg, space, emb)
        lines, hard = report_borderline(dense_edges(emb, threshold), got, threshold)
        assert not hard, f"{space} diverged from the dense path:\n" + "\n".join(lines)


def test_a_caller_supplied_threshold_wins_over_the_spaces_own(tmp_path):
    """The viewer precomputes at `viewer_min`, not at `threshold`."""
    write_config(tmp_path)
    cfg = load_config(cwd=tmp_path)
    emb = rows(60, d=16, seed=11)
    viewer_min = float(cfg.get("spaces.semantic.viewer_min"))
    got = gc.edges_for_space(cfg, "semantic", emb, threshold=viewer_min)
    assert pairs(got) == pairs(dense_edges(emb, viewer_min))
    assert str(viewer_min) in gc.describe(cfg, "semantic", viewer_min)


def test_knn_is_opt_in_per_space(tmp_path):
    write_config(tmp_path, """
        [spaces.lexical]
        strategy = "knn"
        knn_k = 4
        block = 16
        """)
    cfg = load_config(cwd=tmp_path)
    emb = rows(50, d=16, seed=12)
    assert gc.strategy_for(cfg, "lexical") == "knn"
    assert gc.strategy_for(cfg, "semantic") == "threshold"
    assert gc.block_for(cfg, "lexical") == 16
    knn = gc.edges_for_space(cfg, "lexical", emb)
    assert pairs(knn) == pairs(gc.knn_edges(emb, 4, block=16))
    # A threshold handed in is ignored under kNN — the bound is k, not a cut.
    assert pairs(gc.edges_for_space(cfg, "lexical", emb, threshold=0.99)) == pairs(knn)
    assert "k=4" in gc.describe(cfg, "lexical")


def test_an_unknown_strategy_is_refused_naming_the_known_ones(tmp_path):
    write_config(tmp_path, """
        [spaces.semantic]
        strategy = "ann"
        """)
    with pytest.raises(ConfigError) as exc:
        load_config(cwd=tmp_path)
    message = str(exc.value)
    assert "spaces.semantic].strategy" in message
    assert "'threshold'" in message and "'knn'" in message
    assert "ann" in message


@pytest.mark.parametrize("body,key", [
    ('[spaces.semantic]\nknn_k = 0\n', "knn_k"),
    ('[spaces.semantic]\nknn_k = -3\n', "knn_k"),
    ('[spaces.semantic]\nknn_k = "fifteen"\n', "knn_k"),
    ('[spaces.semantic]\nknn_k = 2.5\n', "knn_k"),
    ('[spaces.lexical]\nblock = "big"\n', "block"),
    ('[spaces.lexical]\nblock = 0\n', "block"),
    ('[spaces.finetuned]\nblock = true\n', "block"),
])
def test_a_bad_count_is_refused_naming_the_key(tmp_path, body, key):
    write_config(tmp_path, body)
    with pytest.raises(ConfigError) as exc:
        load_config(cwd=tmp_path)
    assert key in str(exc.value)


@pytest.mark.parametrize("body", [
    '[spaces.semantic]\nstrategy = "ann"\n',
    '[spaces.semantic]\nknn_k = 0\n',
    '[spaces.lexical]\nblock = "big"\n',
])
def test_a_refused_configuration_exits_two(tmp_path, body):
    write_config(tmp_path, body)
    (tmp_path / "synthetic.csv").write_text("Key\n", encoding="utf-8")
    result = subprocess.run(
        command("corpus_config.py"),
        cwd=tmp_path, capture_output=True, text=True,
        env={"PATH": "/usr/bin:/bin"})
    assert result.returncode == 2, result.stdout + result.stderr
    assert "configuration error" in result.stderr


def test_an_unknown_space_is_refused(tmp_path):
    write_config(tmp_path)
    cfg = load_config(cwd=tmp_path)
    for call in (gc.strategy_for, gc.block_for, gc.knn_k_for):
        with pytest.raises(ConfigError):
            call(cfg, "coupling")
    with pytest.raises(ConfigError):
        gc.edges_for_space(cfg, "coupling", rows(4))
