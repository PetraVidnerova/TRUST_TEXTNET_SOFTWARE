"""
Tests for stable paper identity.

A paper's identity used to be its position in a CSV: re-ingesting the same
bibliography in a different order silently moved every external annotation onto
the wrong paper.  These tests pin the replacement — an identifier assigned at
ingest and carried through the canonical CSV, the index, the cluster table and
the exports — by running the real scripts over a small synthetic corpus, once in
source order and once shuffled, and comparing the associations.

Run with:
    uv run python3 -m pytest test_identity.py
"""
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from launch import command
from corpus_network import corpus_config
from corpus_network import paper_identity

REPO_ROOT = Path(__file__).resolve().parent.parent
ID = paper_identity.ID_COLUMN

# Three groups with no vocabulary in common, so the lexical similarity graph has
# three disconnected components and Louvain has to recover exactly them.
GROUPS = {
    "qualia": "phenomenal qualia introspection phenomenal consciousness qualia report",
    "robot":  "mobile robot navigation obstacle mapping robot wheel odometry navigation",
    "folding": "protein folding residue sequence folding kinetics protein chaperone",
}
# The corpus above is deliberately separable.  This one is deliberately not:
# its abstracts are random draws from one shared vocabulary, so the lexical
# similarity graph is a single connected component with no clean community
# structure, and Louvain's greedy tie-breaking really does decide the partition.
# That is the case the shuffled-re-ingest criterion is about.  Checked against
# the row-order clusterer this replaced: shuffling this corpus regrouped papers,
# not merely renumbered the communities, so this corpus can detect the defect.
AMBIGUOUS_VOCAB = (
    "consciousness mind system theory account experience information "
    "representation process state qualia robot protein moral agent model "
    "neural symbol function substrate emergence integration attention "
    "memory report access phenomenal machine brain").split()
AMBIGUOUS_N = 24
AMBIGUOUS_WORDS = 8
AMBIGUOUS_THRESHOLD = 0.08


def connected_rows() -> list[dict]:
    """A fixed, ambiguous corpus — the draws are seeded, so it never varies."""
    text_rnd = random.Random(5)
    # Identifiers whose alphabetical order is not the source order, so canonical
    # order differs from row order in every fixture built from these rows.
    keys = random.Random(99).sample(range(100, 900), AMBIGUOUS_N)
    rows = []
    for i in range(AMBIGUOUS_N):
        words = text_rnd.sample(AMBIGUOUS_VOCAB, AMBIGUOUS_WORDS)
        rows.append({
            "Key": f"C{keys[i]:03d}",
            "Author": f"Author {i}",
            "Publication Year": str(2000 + (i % 20)),
            "Title": f"ambiguous study {i}",
            "Publication Title": "Journal of Ambiguity",
            "Volume": str(i), "Issue": "1", "Pages": f"{i}-{i + 10}",
            "DOI": f"10.2000/amb.{i}",
            "Url": f"http://example.org/amb/{i}",
            "Abstract Note": " ".join(words),
        })
    return rows


SOURCE_ROWS = [
    {
        "Key": f"{name.upper()}{n}",
        "Author": f"Author {name} {n}",
        "Publication Year": str(2000 + n),
        "Title": f"{name} study number {n}",
        "Publication Title": f"Journal of {name}",
        "Volume": str(n),
        "Issue": "1",
        "Pages": f"{n}-{n + 10}",
        "DOI": f"10.1000/{name}.{n}",
        "Url": f"http://example.org/{name}/{n}",
        "Abstract Note": f"{text} variant {n}",
    }
    for name, text in GROUPS.items()
    for n in range(1, 5)
]

CONFIG = """
    [corpus]
    name = "Mini"
    output_dir = "derived"

    [source]
    path = "export.csv"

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

    [spaces.lexical]
    min_df    = 1
    threshold = 0.10

    [clustering]
    louvain_seed = 42
    """

# The ambiguous corpus is only connected at a higher lexical threshold than the
# separable one wants, and 24 papers need UMAP/HDBSCAN settings scaled to them:
# the defaults (min_cluster_size 30) would label every paper noise and the
# UMAP→HDBSCAN methods would then agree trivially in any order.
CONNECTED_CONFIG = CONFIG.replace(
    "threshold = 0.10", f"threshold = {AMBIGUOUS_THRESHOLD}").replace(
    "    louvain_seed = 42", """    louvain_seed = 42
    hdbscan_min_cluster_size = 3
    umap_n_neighbors_lexical = 5
    umap_n_components = 5

    [topics]
    hdbscan_min_cluster_size = 3
    umap_n_neighbors = 5
    umap_n_components = 5
    min_df = 1""")


# One stance per paper, keyed by identifier, in the documented annotation
# schema.  The stance a paper gets is a function of its identifier alone, so
# shuffling the export cannot change who was told what.
CLAIM = "c1"
ANNOTATION_CONFIG = f"""
    [annotation]
    enabled = true

    [[annotation.claims]]
    key   = "{CLAIM}"
    topic = "whether the method generalises"
    pro   = "The method generalises."
    con   = "The method does not generalise."

    [[annotation.sources]]
    name  = "claude"
    label = "Reviewer"
    path  = "stances.jsonl"
    """


def classification_for(key: str) -> str:
    return ["supports", "opposes", "neutral"][sum(map(ord, key)) % 3]


def classifications(keys, unknown=()) -> str:
    return "".join(json.dumps({
        "paper_id": key,
        "claim": CLAIM,
        "stance": classification_for(key),
        "reason": f"because of {key}",
    }) + "\n" for key in [*keys, *unknown])


# ── Fixtures and helpers ─────────────────────────────────────────────────────

def write_csv(path: Path, rows: list[dict], fieldnames=None) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def make_corpus(root: Path, rows=None, *, config=CONFIG,
                annotations=True, unknown=()) -> Path:
    """A source export, a config declaring how to read it, and annotations."""
    root.mkdir(parents=True, exist_ok=True)
    rows = SOURCE_ROWS if rows is None else rows
    write_csv(root / "export.csv", rows, fieldnames=list(SOURCE_ROWS[0]))
    if annotations:
        config = textwrap.dedent(config) + textwrap.dedent(ANNOTATION_CONFIG)
        (root / "stances.jsonl").write_text(
            classifications([r["Key"] for r in rows], unknown), encoding="utf-8")
    (root / "corpus.toml").write_text(textwrap.dedent(config), encoding="utf-8")
    return root


def run(script: str, *args, cwd: Path, expect: int = 0):
    result = subprocess.run([*command(script), *args],
                            cwd=cwd, capture_output=True, text=True)
    assert result.returncode == expect, (
        f"{script} exited {result.returncode}, expected {expect}\n"
        f"--- stdout ---\n{result.stdout}\n--- stderr ---\n{result.stderr}")
    return result


def derived(root: Path, name: str) -> Path:
    return root / "derived" / name


def copy_lexical_as_semantic(root: Path) -> None:
    """Stand the lexical array in for the semantic one, with its own build record.

    Same rows, same order, so the lexical build record — retargeted — is the
    true record of the copy, and the alignment guard every consumer applies
    (the viewer included) vouches for it as it would for a real embedding.
    """
    shutil.copy(derived(root, "Mini_lexical_embeddings.npy"),
                derived(root, "Mini_semantic_embeddings.npy"))
    rec = json.loads(derived(root, "Mini_lexical_embeddings.record.json").read_text())
    rec["artifact"] = "semantic_embeddings"
    rec["array"] = "Mini_semantic_embeddings.npy"
    derived(root, "Mini_semantic_embeddings.record.json").write_text(json.dumps(rec))


def build_pipeline(root: Path, rows=None, *, deep=False, **kwargs) -> Path:
    """Ingest → lexical embeddings → clusters → paper pages.

    ``deep`` adds the two stages that are slow but order-sensitive in their own
    right: the UMAP→HDBSCAN clusterer behind four of the methods, and BERTopic.
    Only the connected fixtures ask for them, since they are the ones whose
    configuration is scaled to a 24-paper corpus.
    """
    make_corpus(root, rows, **kwargs)
    run("csv2csv.py", cwd=root)
    run("embed_tfidf.py", cwd=root)
    # embed_specter2.py --index-only writes the semantic index from the same
    # corpus table, with no model and no array — so the index that donates
    # identity to every table below is the real one, not a copy of the TF-IDF
    # index. The semantic *array* is the TF-IDF one, which shares its row order.
    run("embed_specter2.py", "--index-only", cwd=root)
    copy_lexical_as_semantic(root)
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=root)
    if deep:
        run("cluster_papers.py", "--method", "tfidf", cwd=root)
        run("topic_model.py", "--tfidf", cwd=root)
    run("export_paper_pages.py", cwd=root)
    return root


def shuffled(seed: int = 7) -> list[dict]:
    rows = [dict(row) for row in SOURCE_ROWS]
    random.Random(seed).shuffle(rows)
    return rows


def id_to_row(index_path) -> dict[str, int]:
    return {row[ID]: int(row["row_index"]) for row in read_csv(index_path)}


def id_to_vector(root: Path) -> dict[str, tuple]:
    import numpy as np
    matrix = np.load(derived(root, "Mini_lexical_embeddings.npy"))
    return {pid: tuple(round(v, 6) for v in matrix[row])
            for pid, row in id_to_row(derived(root, "Mini_lexical_index.csv")).items()}


def partition(root: Path, column: str = "cluster_louvain_tfidf") -> set:
    groups: dict[str, set] = {}
    for row in read_csv(derived(root, "Mini_clusters.csv")):
        groups.setdefault(row[column], set()).add(row[ID])
    return {frozenset(members) for members in groups.values()}


def page_for(root: Path, paper_id: str) -> str:
    path = derived(root, "papers") / f"{paper_id}.html"
    assert path.is_file(), f"{path} was not written"
    return path.read_text(encoding="utf-8")


def digests(root: Path, pattern: str = "*.npy") -> dict[str, str]:
    return {p.name: hashlib.md5(p.read_bytes()).hexdigest()
            for p in sorted((root / "derived").glob(pattern))}


# Each corpus is built once for the whole session — every build runs the real
# scripts as subprocesses, which is most of the suite's runtime — and each test
# gets its own copy, so a test that mutates or migrates a corpus cannot affect
# any other.

@pytest.fixture(scope="session")
def _ordered_build(tmp_path_factory):
    return build_pipeline(tmp_path_factory.mktemp("ordered") / "corpus")


@pytest.fixture(scope="session")
def _reordered_build(tmp_path_factory):
    return build_pipeline(tmp_path_factory.mktemp("reordered") / "corpus",
                          shuffled())


@pytest.fixture(scope="session")
def _connected_ordered_build(tmp_path_factory):
    return build_pipeline(tmp_path_factory.mktemp("conn-ordered") / "corpus",
                          connected_rows(), config=CONNECTED_CONFIG, deep=True)


@pytest.fixture(scope="session")
def _connected_reordered_build(tmp_path_factory):
    rows = connected_rows()
    random.Random(11).shuffle(rows)
    return build_pipeline(tmp_path_factory.mktemp("conn-reordered") / "corpus",
                          rows, config=CONNECTED_CONFIG, deep=True)


def _own_copy(master: Path, target: Path) -> Path:
    shutil.copytree(master, target)
    return target


@pytest.fixture
def ordered(_ordered_build, tmp_path):
    return _own_copy(_ordered_build, tmp_path / "ordered")


@pytest.fixture
def reordered(_reordered_build, tmp_path):
    return _own_copy(_reordered_build, tmp_path / "reordered")


@pytest.fixture
def connected_ordered(_connected_ordered_build, tmp_path):
    return _own_copy(_connected_ordered_build, tmp_path / "connected-ordered")


@pytest.fixture
def connected_reordered(_connected_reordered_build, tmp_path):
    return _own_copy(_connected_reordered_build, tmp_path / "connected-reordered")


# ── Ingest assigns identity ──────────────────────────────────────────────────

def test_ingest_writes_the_identifier_as_a_canonical_field(tmp_path):
    root = make_corpus(tmp_path)
    run("csv2csv.py", cwd=root)
    rows = read_csv(derived(root, "Mini.csv"))
    assert list(rows[0]) == corpus_config.CANONICAL_FIELDS
    assert [row[ID] for row in rows] == [r["Key"] for r in SOURCE_ROWS]


def test_identifier_is_the_first_canonical_field():
    assert corpus_config.CANONICAL_FIELDS[0] == ID


def test_index_maps_identifier_to_array_row(ordered):
    index = read_csv(derived(ordered, "Mini_lexical_index.csv"))
    assert list(index[0])[:2] == ["row_index", ID]
    assert [int(row["row_index"]) for row in index] == list(range(len(index)))
    assert {row[ID] for row in index} == {r["Key"] for r in SOURCE_ROWS}


def test_cluster_table_carries_the_identifier(ordered):
    rows = read_csv(derived(ordered, "Mini_clusters.csv"))
    assert ID in rows[0]
    assert {row[ID] for row in rows} == {r["Key"] for r in SOURCE_ROWS}


# ── Shuffled re-ingest: the association is by identity, not position ─────────

def test_shuffling_the_source_really_does_move_the_rows(ordered, reordered):
    """Guards the tests below: without this the comparisons prove nothing."""
    assert id_to_row(derived(ordered, "Mini_lexical_index.csv")) \
        != id_to_row(derived(reordered, "Mini_lexical_index.csv"))


def test_shuffled_reingest_preserves_paper_to_embedding(ordered, reordered):
    assert id_to_vector(ordered) == id_to_vector(reordered)


def test_shuffled_reingest_preserves_paper_to_cluster(ordered, reordered):
    """The corpus is built as three disconnected components, so the partition is
    forced by the graph and any difference could only come from identity losing
    track of which paper a row is. Louvain's own tie-breaking is order-sensitive
    on a connected graph, which identity neither causes nor can fix."""
    assert partition(ordered) == partition(reordered)
    # and the clustering is the one the corpus was built to have
    assert len(partition(ordered)) == len(GROUPS)


def test_the_connected_corpus_really_is_connected(connected_ordered):
    """Guards the test below: on a separable graph it would prove nothing."""
    import networkx as nx
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    matrix = np.load(derived(connected_ordered, "Mini_lexical_embeddings.npy"))
    sim = cosine_similarity(matrix)
    G = nx.Graph()
    G.add_nodes_from(range(len(matrix)))
    i_idx, j_idx = np.triu_indices(len(matrix), k=1)
    sims = sim[i_idx, j_idx]
    mask = sims >= AMBIGUOUS_THRESHOLD
    G.add_edges_from((int(i), int(j)) for i, j in zip(i_idx[mask], j_idx[mask]))
    assert nx.number_connected_components(G) == 1
    # and Louvain has a real choice to make: more than one community
    assert len(partition(connected_ordered)) > 1


def test_shuffled_reingest_preserves_paper_to_cluster_when_connected(
        connected_ordered, connected_reordered):
    """The acceptance criterion, on the corpus where it is hard.

    Clustering runs in canonical paper_id order, so permuting the rows cannot
    reach the partition — Louvain sees the same node order either way.
    """
    assert id_to_row(derived(connected_ordered, "Mini_lexical_index.csv")) \
        != id_to_row(derived(connected_reordered, "Mini_lexical_index.csv"))
    assert partition(connected_ordered) == partition(connected_reordered)


# The same corpus, but with the lexical space asking for a k-nearest graph
# instead of a threshold one.  k = 3 on 24 papers is far sparser than the
# threshold graph, so the two partitions cannot coincide by accident.
KNN_CONFIG = CONNECTED_CONFIG.replace(
    "    min_df    = 1",
    '    min_df    = 1\n    strategy  = "knn"\n    knn_k     = 3')


def test_louvain_honours_the_spaces_graph_strategy(connected_ordered):
    """`[spaces.<name>].strategy` has to reach the clusterer.

    The threshold is passed in by the caller and every space ships the same
    default strategy and block, so a builder wired to the wrong space produces
    identical output. Changing one space's *strategy* is what makes the wiring
    observable.
    """
    root = connected_ordered
    by_threshold = partition(root)

    (root / "corpus.toml").write_text(textwrap.dedent(KNN_CONFIG), encoding="utf-8")
    run("cluster_papers.py", "--method", "louvain_tfidf", cwd=root)
    by_knn = partition(root)

    rows = read_csv(derived(root, "Mini_clusters.csv"))
    assert {row[ID] for row in rows} == {r["Key"] for r in connected_rows()}
    assert all(row["cluster_louvain_tfidf"] not in ("", "-1") for row in rows), \
        "a paper was left unplaced by the k-nearest graph"
    assert by_knn != by_threshold, \
        "the k-nearest graph gave the threshold graph's partition — " \
        "strategy never reached run_louvain_tfidf"


def id_to_cluster(root: Path, column: str) -> dict[str, str]:
    return {row[ID]: row[column]
            for row in read_csv(derived(root, "Mini_clusters.csv"))}


def test_umap_hdbscan_clustering_survives_the_reingest(
        connected_ordered, connected_reordered):
    """`--method tfidf` is UMAP→HDBSCAN, the path behind four of the methods.

    It is order-sensitive twice over — the kNN graph UMAP builds and the SGD it
    then runs both depend on the order rows arrive in — so canonical order has
    to cover it as well as Louvain.
    """
    a = id_to_cluster(connected_ordered, "cluster_tfidf")
    b = id_to_cluster(connected_reordered, "cluster_tfidf")
    assert set(a) == set(b)
    assert a == b

    # …and the clustering has to be worth comparing: if every paper were noise
    # the two would agree for an uninteresting reason.
    assigned = [cid for cid in a.values() if int(cid) >= 0]
    assert len(assigned) >= 3, f"almost everything is noise: {sorted(a.values())}"
    assert len(set(assigned)) >= 1


def test_topic_model_survives_the_reingest(connected_ordered, connected_reordered):
    """BERTopic's UMAP and HDBSCAN are order-sensitive the same way.

    Passing pre-computed embeddings means no model is downloaded and no GPU is
    needed, so this runs the real topic_model.py.
    """
    a = id_to_cluster(connected_ordered, "cluster_topic_tfidf")
    b = id_to_cluster(connected_reordered, "cluster_topic_tfidf")
    assert set(a) == set(b)
    assert a == b
    assert any(int(cid) >= 0 for cid in a.values()), "every paper is noise"


def test_topic_labels_are_written_for_both_orders(connected_ordered,
                                                  connected_reordered):
    import json
    labels = [json.loads(derived(root, "Mini_topic_labels_lexical.json")
                         .read_text(encoding="utf-8"))
              for root in (connected_ordered, connected_reordered)]
    assert labels[0] == labels[1]


def test_cluster_ids_are_a_function_of_the_corpus_not_the_order(
        connected_ordered, connected_reordered):
    """Not just the grouping — the community numbers match too."""
    def labels_by_id(root):
        return {row[ID]: row["cluster_louvain_tfidf"]
                for row in read_csv(derived(root, "Mini_clusters.csv"))}
    assert labels_by_id(connected_ordered) == labels_by_id(connected_reordered)


def test_shuffled_reingest_preserves_paper_to_annotation(ordered, reordered):
    for row in SOURCE_ROWS:
        key = row["Key"]
        expected = classification_for(key)
        for root in (ordered, reordered):
            page = page_for(root, key)
            assert f">{expected}</span>" in page, f"{key} in {root}"
            assert f"because of {key}" in page


@pytest.mark.parametrize("fixture", ["ordered", "reordered"])
def test_each_page_carries_its_own_abstract(fixture, request):
    """The abstract is joined onto the page by paper_id, not by row."""
    root = request.getfixturevalue(fixture)
    for row in SOURCE_ROWS:
        page = page_for(root, row["Key"])
        assert f"<p>{row['Abstract Note']}</p>" in page, row["Key"]
        others = [r["Abstract Note"] for r in SOURCE_ROWS if r is not row]
        assert not any(f"<p>{text}</p>" in page for text in others)


def test_paper_page_url_survives_the_reingest(ordered, reordered):
    names = {p.name for p in (derived(ordered, "papers")).iterdir()}
    assert names == {p.name for p in (derived(reordered, "papers")).iterdir()}
    assert names == {f"{r['Key']}.html" for r in SOURCE_ROWS}


def test_no_positional_page_remains(ordered):
    stale = [p.name for p in derived(ordered, "papers").iterdir()
             if re.fullmatch(r"\d+\.html", p.name)]
    assert stale == []


def test_positional_pages_from_an_earlier_run_are_removed(ordered):
    pages = derived(ordered, "papers")
    for i in range(len(SOURCE_ROWS)):
        (pages / f"{i}.html").write_text("stale", encoding="utf-8")
    run("export_paper_pages.py", cwd=ordered)
    assert {p.name for p in pages.iterdir()} == {f"{r['Key']}.html"
                                                 for r in SOURCE_ROWS}


def graph_of(root: Path) -> str:
    run("export_html.py", cwd=root)
    return derived(root, "graph.html").read_text(encoding="utf-8")


def js_const(html: str, name: str) -> object:
    match = re.search(r"const %s\s+= (.*?);\s*(?://|$)" % name, html, re.M)
    assert match, f"graph.html carries no {name}"
    return json.loads(match.group(1))


def test_every_graph_link_resolves_to_a_page(ordered):
    """The viewer's per-paper links are built from the same identifiers."""
    html = graph_of(ordered)
    linked = js_const(html, "PAPER_PAGES")
    assert linked == [f"{row[ID]}.html"
                      for row in read_csv(derived(ordered, "Mini_semantic_index.csv"))]
    for name in linked:
        assert (derived(ordered, "papers") / name).is_file()


@pytest.mark.parametrize("fixture", ["ordered", "reordered"])
def test_graph_annotations_land_on_the_right_paper(fixture, request):
    """The graph's classification map is keyed by node, so a join that drifted
    would colour the wrong nodes — silently, since every id would still match
    some paper.  Check the label per identifier, in both ingest orders."""
    root = request.getfixturevalue(fixture)
    html = graph_of(root)
    clf = js_const(html, "CLF_NODE_DATA")
    index = read_csv(derived(root, "Mini_semantic_index.csv"))

    assert len(clf) == len(index), "some paper has no classification"
    for node, row in enumerate(index):
        assert clf[str(node)][CLAIM]["claude"] == classification_for(row[ID]), (
            f"node {node} ({row[ID]}) carries another paper's classification")


def test_graph_edge_pools_are_the_configured_spaces_edges(ordered):
    """Each pool must be *that space's* edges, at *that space's* viewer_min.

    Nothing else here looks at the edges, so a call wired to the wrong space —
    the lexical pool built at the semantic viewer_min, say, which against
    TF-IDF cosines near 0.02 yields nothing at all — would leave the graph
    empty of lexical edges and every other test green.
    """
    import numpy as np
    from corpus_network import graph_construction

    root = ordered
    # The semantic array here is a copy of the lexical one, so give the
    # semantic space a viewer_min those vectors can clear — an empty pool
    # compared against an empty expectation would prove nothing — and one that
    # differs from the lexical space's, so the two pools cannot coincide.  The
    # corpus's cosines are bimodal: 66 pairs clear 0.02, only the 18
    # within-group ones clear the lexical default of 0.08.
    (root / "corpus.toml").write_text(
        textwrap.dedent(CONFIG) + '\n[spaces.semantic]\nviewer_min = 0.02\n',
        encoding="utf-8")
    html = graph_of(root)
    cfg = corpus_config.load_config(cwd=root)

    pools = js_const(html, "POOLS")
    for mode, space, array in [("sim", "semantic", "Mini_semantic_embeddings.npy"),
                               ("tfidf", "lexical", "Mini_lexical_embeddings.npy")]:
        embeddings = np.load(derived(root, array)).astype(np.float32)
        expected = [[i, j, round(w, 4)] for i, j, w in
                    graph_construction.edges_for_space(
                        cfg, space, embeddings,
                        threshold=float(cfg.get(f"spaces.{space}.viewer_min")))]
        assert expected, f"the {space} space produced no edges to compare"
        assert pools[mode]["edges"] == expected, (
            f"POOLS.{mode} is not the {space} space's edges at its viewer_min")
    assert pools["sim"]["edges"] != pools["tfidf"]["edges"], \
        "the two pools coincide, so this test cannot tell them apart"


# ── Bibliographic coupling stays aligned ─────────────────────────────────────

def write_references(root: Path, paper_ids=None,
                     shared="https://openalex.org/Wshared"):
    """Give the first three papers a shared reference, so coupling is non-empty.

    The coupling step takes its row order and OpenAlex ids from the corpus
    table, so they go where find_openalex_ids.py would put them: an enriched
    copy of the canonical table with an ``openalex_id`` column.
    """
    corpus = read_csv(derived(root, "Mini.csv"))
    rows = []
    for i, row in enumerate(corpus):
        oid = f"https://openalex.org/W{9000 + i}"
        row["openalex_id"] = oid
        refs = [shared] if i < 3 else [f"https://openalex.org/W{5000 + i}"]
        rows.append({"openalex_id": oid, "references": "|".join(refs)})
    write_csv(derived(root, "Mini_openalex.csv"), corpus)
    write_csv(derived(root, "Mini_references.csv"), rows)


def test_coupling_names_both_papers_by_identifier(ordered):
    write_references(ordered)
    run("compute_coupling.py", cwd=ordered)

    assert derived(ordered, "Mini_coupling.npz").is_file()
    pairs = read_csv(derived(ordered, "Mini_coupling.csv"))
    assert pairs, "no coupling pairs were written"
    assert {f"{ID}_i", f"{ID}_j"} <= set(pairs[0])

    corpus = {i: row[ID]
              for i, row in enumerate(read_csv(derived(ordered, "Mini_openalex.csv")))}
    for pair in pairs:
        # the identifier named must be the one occupying that matrix row
        assert pair[f"{ID}_i"] == corpus[int(pair["idx_i"])]
        assert pair[f"{ID}_j"] == corpus[int(pair["idx_j"])]


def test_coupling_refuses_a_corpus_table_without_openalex_ids(ordered):
    """Without the enriched table the canonical one supplies the rows, and it
    has no openalex_id column: no paper could be matched to its references."""
    write_references(ordered)
    derived(ordered, "Mini_openalex.csv").unlink()

    result = run("compute_coupling.py", cwd=ordered, expect=2)
    assert "no 'openalex_id' column" in result.stderr
    assert "find_openalex_ids.py" in result.stderr
    assert not derived(ordered, "Mini_coupling.npz").exists()
    assert not derived(ordered, "Mini_coupling.record.json").exists()


# ── Refusals ─────────────────────────────────────────────────────────────────

def test_row_without_an_identifier_refuses_before_writing(tmp_path):
    rows = [dict(row) for row in SOURCE_ROWS]
    rows[3]["Key"] = ""
    rows[9]["Key"] = "   "
    root = make_corpus(tmp_path, rows)

    result = run("csv2csv.py", cwd=root, expect=2)
    assert "2 of 12 rows have no identifier" in result.stderr
    assert "'Key'" in result.stderr
    # locating detail: the source line and the paper's title
    assert "line 5" in result.stderr and "line 11" in result.stderr
    assert rows[3]["Title"] in result.stderr
    assert not derived(root, "Mini.csv").exists()


def test_duplicate_identifiers_refuse_naming_the_collision(tmp_path):
    rows = [dict(row) for row in SOURCE_ROWS]
    rows[5]["Key"] = rows[2]["Key"]
    root = make_corpus(tmp_path, rows)

    result = run("csv2csv.py", cwd=root, expect=2)
    assert "1 identifier(s) are shared by 2 rows" in result.stderr
    assert repr(rows[2]["Key"]) in result.stderr
    assert "line 4" in result.stderr and "line 7" in result.stderr
    assert not derived(root, "Mini.csv").exists()


def test_config_mapping_no_key_refuses_naming_it(tmp_path):
    without_key = CONFIG.replace('    key      = "Key"\n', "")
    root = make_corpus(tmp_path, config=without_key)

    result = run("csv2csv.py", cwd=root, expect=2)
    assert "[source.fields].key" in result.stderr
    assert not (root / "derived").exists()


def test_resolver_refuses_a_config_without_a_key_mapping(tmp_path):
    (tmp_path / "corpus.toml").write_text(
        textwrap.dedent(CONFIG.replace('    key      = "Key"\n', "")),
        encoding="utf-8")
    with pytest.raises(corpus_config.ConfigError) as exc:
        corpus_config.load_config(cwd=tmp_path, argv=[])
    assert "[source.fields].key" in str(exc.value)


def test_key_is_resolved_through_the_paper_id_field(tmp_path):
    (tmp_path / "corpus.toml").write_text(textwrap.dedent(CONFIG), encoding="utf-8")
    cfg = corpus_config.load_config(cwd=tmp_path, argv=[])
    assert cfg.field(ID) == "Key"
    assert cfg.id_source_column == "Key"


# ── Annotations naming an unknown paper ──────────────────────────────────────

def test_unknown_annotation_id_is_counted_and_the_export_completes(tmp_path):
    root = build_pipeline(tmp_path / "unknown", unknown=("GHOST1", "GHOST2"))
    result = run("export_paper_pages.py", cwd=root)

    assert "2 annotation record(s) name a paper or claim absent" in result.stdout
    assert "claude: 2 record(s) skipped" in result.stdout
    assert "GHOST1" in result.stdout
    # the corpus itself is unaffected
    assert {p.name for p in derived(root, "papers").iterdir()} == {
        f"{r['Key']}.html" for r in SOURCE_ROWS}
    key = SOURCE_ROWS[0]["Key"]
    assert f">{classification_for(key)}</span>" in page_for(root, key)


# ── Legacy artifacts: identity attached, no array regenerated ────────────────

def strip_ids(path: Path) -> None:
    """Rewrite a table as it looked before identity existed."""
    rows = read_csv(path)
    fields = [f for f in rows[0] if f != ID]
    write_csv(path, [{f: row[f] for f in fields} for row in rows], fields)


def make_legacy(root: Path) -> dict[str, str]:
    for name in ("Mini.csv", "Mini_openalex.csv", "Mini_keywords.csv",
                 "Mini_lexical_index.csv", "Mini_semantic_index.csv", "Mini_clusters.csv"):
        if derived(root, name).exists():
            strip_ids(derived(root, name))
    return digests(root)


def test_legacy_tables_get_identifiers_without_touching_any_array(ordered):
    before = make_legacy(ordered)
    assert ID not in read_csv(derived(ordered, "Mini_lexical_index.csv"))[0]

    run("migrate_identity.py", cwd=ordered)

    index = read_csv(derived(ordered, "Mini_lexical_index.csv"))
    assert [row[ID] for row in index] == [r["Key"] for r in SOURCE_ROWS]
    clusters = read_csv(derived(ordered, "Mini_clusters.csv"))
    assert [row[ID] for row in clusters] == [r["Key"] for r in SOURCE_ROWS]
    assert ID in read_csv(derived(ordered, "Mini.csv"))[0]
    assert digests(ordered) == before, "an embedding array was modified"


def test_migration_names_a_runnable_command_for_what_it_leaves_stale(ordered):
    make_legacy(ordered)
    derived(ordered, "graph.html").write_text("<html></html>", encoding="utf-8")
    result = run("migrate_identity.py", cwd=ordered)
    assert "Left stale on purpose" in result.stdout
    assert "uv run python3 -m corpus_network.export_html" in result.stdout
    assert "uv run python3 export_html.py" not in result.stdout


def test_migration_is_idempotent(ordered):
    make_legacy(ordered)
    run("migrate_identity.py", cwd=ordered)
    after_first = {p.name: p.read_bytes()
                   for p in sorted((ordered / "derived").glob("*.csv"))}
    arrays = digests(ordered)

    run("migrate_identity.py", cwd=ordered)
    after_second = {p.name: p.read_bytes()
                    for p in sorted((ordered / "derived").glob("*.csv"))}
    assert after_second == after_first
    assert digests(ordered) == arrays


def test_migration_stops_when_the_index_order_disagrees(ordered):
    make_legacy(ordered)
    index = read_csv(derived(ordered, "Mini_semantic_index.csv"))
    index[0], index[1] = index[1], index[0]
    write_csv(derived(ordered, "Mini_semantic_index.csv"), index)

    result = run("migrate_identity.py", cwd=ordered, expect=2)
    # Which column it names depends on VERIFY_COLUMNS' order; that the two
    # swapped rows are the ones reported is the part that matters.
    assert "does not match" in result.stdout
    assert "row 0:" in result.stdout and "row 1:" in result.stdout
    assert "Refusing to guess" in result.stdout
    # the table it refused on is untouched
    assert read_csv(derived(ordered, "Mini_semantic_index.csv")) == index


def test_check_mode_writes_nothing(ordered):
    make_legacy(ordered)
    before = {p.name: p.read_bytes()
              for p in sorted((ordered / "derived").glob("*"))
              if p.is_file()}
    run("migrate_identity.py", "--check", cwd=ordered)
    after = {p.name: p.read_bytes()
             for p in sorted((ordered / "derived").glob("*")) if p.is_file()}
    assert after == before


# ── Rebuilding an index without touching an array ────────────────────────────

# Both embedders write an index; the semantic one is what donates identity to
# every other table, so neither may be left untested.
EMBEDDERS = [("embed_tfidf.py", "Mini_lexical_index.csv"),
             ("embed_specter2.py", "Mini_semantic_index.csv")]


@pytest.mark.parametrize("script,index_name", EMBEDDERS)
def test_index_only_rebuild_touches_no_array(ordered, script, index_name):
    before = digests(ordered)
    index_before = derived(ordered, index_name).read_bytes()

    result = run(script, "--index-only", cwd=ordered)

    assert "no embedding array touched" in result.stdout
    assert digests(ordered) == before
    assert derived(ordered, index_name).read_bytes() == index_before


@pytest.mark.parametrize("script,index_name", EMBEDDERS)
def test_index_only_rebuild_refuses_when_the_corpus_order_diverges(
        ordered, script, index_name):
    """The array is addressed by row, so a reordered corpus table must not
    silently rewrite the index it is aligned with."""
    target = (derived(ordered, "Mini_openalex.csv")
              if derived(ordered, "Mini_openalex.csv").exists()
              else derived(ordered, "Mini.csv"))
    rows = read_csv(target)
    rows[0], rows[4] = rows[4], rows[0]
    write_csv(target, rows)
    index_before = derived(ordered, index_name).read_bytes()

    result = run(script, "--index-only", cwd=ordered, expect=2)
    assert "does not match" in result.stderr
    assert derived(ordered, index_name).read_bytes() == index_before


def test_full_embed_accepts_a_corpus_that_gained_a_paper(ordered):
    """A full embed writes the array and the index together from the same rows,
    so it cannot misalign them — and must not refuse a grown bibliography.

    Run against embed_tfidf.py, the embedder that needs no model; both share
    one index writer, whose verifying branch the --index-only tests above cover.
    """
    rows = read_csv(ordered / "export.csv")
    rows.append({**rows[0], "Key": "NEWPAPER", "Title": "a later addition",
                 "DOI": "10.1000/new.1"})
    write_csv(ordered / "export.csv", rows)
    run("csv2csv.py", cwd=ordered)

    run("embed_tfidf.py", cwd=ordered)

    index = read_csv(derived(ordered, "Mini_lexical_index.csv"))
    assert len(index) == len(rows)
    assert "NEWPAPER" in {row[ID] for row in index}


# ── The identity helpers themselves ──────────────────────────────────────────

def test_validate_ids_accepts_a_clean_table():
    rows = [{ID: "A", "title": "a"}, {ID: "B", "title": "b"}]
    assert paper_identity.validate_ids(rows, source_column="Key") == ["A", "B"]


def test_validate_ids_reports_counts_and_caps_the_listing():
    rows = [{ID: "", "title": f"paper {i}"} for i in range(30)]
    with pytest.raises(paper_identity.IdentityError) as exc:
        paper_identity.validate_ids(rows, source_column="Key")
    message = str(exc.value)
    assert "30 of 30 rows have no identifier" in message
    assert "and 20 more" in message


def test_page_stems_are_stable_under_reordering():
    ids = ["AAA", "BBB", "CCC"]
    stems = dict(zip(ids, paper_identity.page_stems(ids)))
    flipped = list(reversed(ids))
    assert dict(zip(flipped, paper_identity.page_stems(flipped))) == stems


def test_page_stems_sanitise_and_stay_unique():
    ids = ["a/b", "a:b", "../../etc/passwd", "", "ok-1"]
    stems = paper_identity.page_stems(ids)
    assert len(set(stems)) == len(ids), stems
    for stem in stems:
        assert re.fullmatch(r"[A-Za-z0-9._-]+", stem), stem
        assert os.sep not in stem and ".." not in stem.strip("-")


def test_compare_rows_finds_order_differences():
    left = [{"title": "a", "doi": "1"}, {"title": "b", "doi": "2"}]
    right = [{"title": "b", "doi": "2"}, {"title": "a", "doi": "1"}]
    assert paper_identity.compare_rows(left, right)
    assert paper_identity.compare_rows(left, left) == []
    assert paper_identity.compare_rows(left, left[:1])


def test_compare_rows_ignores_whitespace_case_and_missing_values():
    left = [{"title": " The  Mind ", "doi": "10.1/A"}]
    right = [{"title": "the mind", "doi": "10.1/a"}]
    assert paper_identity.compare_rows(left, right) == []
    assert paper_identity.compare_rows([{"title": None}], [{"title": ""}],
                                       columns=("title",)) == []


# ── Page filenames, in detail ────────────────────────────────────────────────

@pytest.mark.parametrize("paper_id,expected", [
    ("ABCD1234", "ABCD1234"),
    ("10.1000/xyz", "10.1000-xyz"),
    ("a b c", "a-b-c"),
    ("../../etc/passwd", "etc-passwd"),
    ("-leading-and-trailing-", "leading-and-trailing"),
])
def test_sanitize_id_keeps_safe_names_recognisable(paper_id, expected):
    assert paper_identity.sanitize_id(paper_id) == expected


@pytest.mark.parametrize("paper_id", ["", "   ", "...", "/", "///", "CON", "nul",
                                      "com1", "LPT9"])
def test_sanitize_id_replaces_empty_and_reserved_names(paper_id):
    stem = paper_identity.sanitize_id(paper_id)
    assert stem.startswith("paper-"), stem
    assert re.fullmatch(r"[A-Za-z0-9._-]+", stem)
    # deterministic: the same identifier always yields the same stem
    assert stem == paper_identity.sanitize_id(paper_id)


def test_sanitize_id_truncates_a_very_long_identifier():
    stem = paper_identity.sanitize_id("x" * 500)
    assert len(stem) == paper_identity.MAX_STEM


def test_page_stems_separate_identifiers_that_sanitise_alike():
    stems = paper_identity.page_stems(["a/b", "a:b", "a b"])
    assert len(set(stems)) == 3, stems
    assert all(stem.startswith("a-b-") for stem in stems), stems


def test_page_stems_separate_identifiers_differing_only_in_case():
    """macOS and Windows would make these one file, and one page would
    overwrite the other while both were still linked from the graph."""
    stems = paper_identity.page_stems(["ABCD1234", "abcd1234"])
    assert len({stem.casefold() for stem in stems}) == 2, stems


def test_page_stems_survive_a_repeated_identifier():
    stems = paper_identity.page_stems(["DUP", "DUP", "OTHER"])
    assert len(set(stems)) == 3, stems


# ── The canonical analysis order ─────────────────────────────────────────────

def test_canonical_order_sorts_by_identifier():
    order = paper_identity.CanonicalOrder(["C", "A", "B"])
    assert order.usable
    assert order.reorder(["c", "a", "b"]) == ["a", "b", "c"]
    assert order.restore(order.reorder([10, 20, 30])) == [10, 20, 30]
    assert [order.rank(i) for i in range(3)] == [2, 0, 1]
    assert list(order.nodes(3)) == [1, 2, 0]


@pytest.mark.parametrize("ids", [[], ["A", ""], ["A", "A"]])
def test_canonical_order_is_the_identity_without_usable_identifiers(ids):
    order = paper_identity.CanonicalOrder(ids)
    assert not order.usable
    assert order.reorder([1, 2]) == [1, 2]
    assert order.restore([1, 2]) == [1, 2]
    assert list(order.nodes(2)) == [0, 1]
    assert order.rank(1) == 1


@pytest.mark.parametrize("call", [
    lambda o: o.reorder([1, 2]),
    lambda o: o.restore([1, 2]),
    lambda o: o.nodes(2),
    lambda o: o.rank(5),
])
def test_canonical_order_refuses_a_different_corpus(call):
    """Every operation is guarded: a silent fallback to row order here is the
    defect the order exists to remove, and a bare IndexError explains nothing."""
    order = paper_identity.CanonicalOrder(["A", "B", "C"])
    with pytest.raises(paper_identity.IdentityError) as exc:
        call(order)
    assert "canonical order" in str(exc.value)


def test_canonical_order_apply_refuses_a_different_corpus():
    import numpy as np
    order = paper_identity.CanonicalOrder(["A", "B", "C"])
    with pytest.raises(paper_identity.IdentityError):
        order.apply(np.zeros((2, 4)))


# ── Reporting annotations that name an unknown paper ─────────────────────────

def test_unmatched_annotations_counts_records_and_identifiers():
    unmatched = paper_identity.UnmatchedAnnotations()
    for pid in ["G1", "G1", "G2"]:
        unmatched.record("claude", pid)
    unmatched.record("gemini", "G3")
    assert unmatched.total == 4

    lines = []
    unmatched.report(lines.append)
    assert len(lines) == 2
    assert "claude: 3 record(s) skipped" in lines[0]
    assert "2 identifier(s) not in this corpus" in lines[0]
    assert "G1, G2" in lines[0]
    assert "gemini: 1 record(s) skipped" in lines[1]


def test_unmatched_annotations_caps_the_identifier_listing():
    unmatched = paper_identity.UnmatchedAnnotations()
    for i in range(9):
        unmatched.record("claude", f"G{i}")
    lines = []
    unmatched.report(lines.append)
    assert "and 4 more" in lines[0]


# ── Identifier gaps are described as what they are ───────────────────────────

def test_id_gap_distinguishes_a_missing_column_from_blank_cells():
    assert paper_identity.id_gap([{ID: "A"}], "t") is None
    assert "carries no" in paper_identity.id_gap([{"title": "x"}], "t")
    blanks = paper_identity.id_gap([{ID: "A"}, {ID: ""}, {ID: "  "}], "t")
    assert "2 of 3 rows have a blank" in blanks
    assert "carries no" not in blanks


def test_compare_rows_refuses_an_ambiguous_content_key():
    """Two rows sharing authors+year+title+doi cannot be told apart by content,
    so identifiers must not be transferred to them by position."""
    same = {"authors": "Saad", "year": "", "title": "same paper", "doi": ""}
    legacy = [dict(same), dict(same)]
    donor = [{**same, ID: "A"}, {**same, ID: "B"}]
    problems = paper_identity.compare_rows(legacy, donor, left="legacy",
                                           right="donor")
    assert problems and "is not unique" in problems[0]


def test_compare_rows_uses_the_identifier_when_both_sides_have_one():
    left = [{ID: "A", "title": "one"}]
    right = [{ID: "A", "title": "a different title entirely"}]
    assert paper_identity.compare_rows(left, right) == []
    assert paper_identity.compare_rows(left, [{ID: "B", "title": "one"}])
