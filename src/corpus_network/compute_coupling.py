"""
Compute bibliographic coupling matrix from fetched OpenAlex references.

Bibliographic coupling score(i, j) = number of references shared by papers i and j.

Row *i* of the coupling matrix is row *i* of the corpus table the embedding
arrays are built from (``paper_identity.corpus_rows``: the OpenAlex-enriched
table), hence embedding row *i*.  Row order, identifiers, titles and OpenAlex
ids all come from that one table — not from the cluster table, which clustering
writes downstream — so the matrix can be rebuilt for any corpus, including one
that has just changed.  The matrix is written together with a build record
naming the ``paper_id`` of every row, which ``verify_alignment.py`` checks, and
the pair CSV names both papers by identifier as well as by row, so which paper a
row is never has to be inferred.

Every row matched to an OpenAlex id receives that id's references — rows
sharing one id all do, and couple with each other at the id's full reference
count; the shared ids are printed.  So are the papers without an id and the ids
whose reference fetch ``failed`` (or has no recorded outcome): their rows are
all-zero because nothing is known about them, not because they share nothing.

Output (paths from the corpus configuration):
    "coupling_npz"    — sparse coupling matrix (N×N, scipy CSR), row i = corpus row i
    "coupling_record" — build record: the paper_id sequence the matrix rows hold
    "coupling_csv"    — non-zero pairs: idx_i, idx_j, paper_id_i, paper_id_j, score

A missing corpus table, references CSV or an empty one is a stated refusal,
naming the script that produces it, before anything is written.

Usage:
    uv run python3 -m corpus_network.compute_coupling
    uv run python3 -m corpus_network.compute_coupling --config other_corpus.toml
"""
import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import scipy.sparse as sp

from corpus_network import alignment
from corpus_network import corpus_config
from corpus_network import openalex_client
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

REFERENCES_FILE = CFG.artifact("references")
OUTPUT_NPZ      = CFG.artifact("coupling_npz")
OUTPUT_CSV      = CFG.artifact("coupling_csv")

OPENALEX_PREFIX = "https://openalex.org/"


def load_papers(cfg) -> tuple[list[dict], str]:
    """The corpus table supplying row order, identifiers and OpenAlex ids.

    Refuses a table without identifiers or without an ``openalex_id`` column —
    the canonical table has none; ``find_openalex_ids.py`` writes the enriched
    one that does.
    """
    try:
        rows, path = paper_identity.corpus_rows(cfg)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))
    if not rows:
        corpus_config.fail(f"{path} holds no papers — nothing to couple; re-run "
                           "csv2csv.py on a non-empty source export")
    gap = paper_identity.id_gap(rows, path)
    if gap:
        corpus_config.fail(f"{gap} — cannot say which paper each coupling-matrix "
                           "row is; re-run csv2csv.py")
    if "openalex_id" not in rows[0]:
        corpus_config.fail(
            f"{path} has no 'openalex_id' column, so no paper can be matched to "
            f"its references — run find_openalex_ids.py first to write "
            f"{cfg.artifact('openalex')}")
    return rows, path


def load_references(cfg) -> pd.DataFrame:
    """The fetched reference lists, or a stated refusal naming their producer."""
    path = cfg.artifact("references")
    if not os.path.exists(path):
        corpus_config.fail(f"{path} not found — the coupling matrix is built from "
                           "the papers' reference lists; run fetch_references.py "
                           "first (it needs [openalex].contact and network access)")
    try:
        refs = pd.read_csv(path).fillna("")
    except pd.errors.EmptyDataError:
        refs = pd.DataFrame()
    if refs.empty or not {"openalex_id", "references"} <= set(refs.columns):
        corpus_config.fail(
            f"{path} holds no reference rows — either no paper has an OpenAlex "
            "id (see find_openalex_ids.py and its match_method column), or "
            "fetch_references.py has not completed (re-run it)")
    return refs


def _report_reference_gaps(id_to_rows, status_by_id, printer) -> None:
    """Warn about matched papers whose references are missing or unknown."""
    def papers(ids):
        return sum(len(id_to_rows[oid]) for oid in ids)

    failed = [oid for oid in id_to_rows if status_by_id.get(oid) == "failed"]
    not_found = [oid for oid in id_to_rows if status_by_id.get(oid) == "not_found"]
    unknown = [oid for oid in id_to_rows if status_by_id.get(oid) == ""]
    missing = [oid for oid in id_to_rows if oid not in status_by_id]
    if failed:
        printer(f"WARNING: {len(failed)} OpenAlex id(s) ({papers(failed)} papers) "
                "have references whose fetch failed — their rows couple with "
                "nothing; re-run fetch_references.py to retry them")
    if unknown:
        printer(f"WARNING: {len(unknown)} OpenAlex id(s) ({papers(unknown)} papers) "
                "have an empty reference list with no recorded status — "
                "re-run fetch_references.py to settle them")
    if missing:
        printer(f"WARNING: {len(missing)} OpenAlex id(s) ({papers(missing)} papers) "
                "have no reference row at all — re-run fetch_references.py")
    if not_found:
        printer(f"  {len(not_found)} OpenAlex id(s) not found by OpenAlex")


def coupling_matrix(rows, refs_df, printer=print):
    """The coupling matrix for ``rows`` (in their order) and its non-zero pairs.

    Writes nothing, so the result can be compared with a matrix already on disk.
    """
    n = len(rows)
    # One OpenAlex id may be matched to several rows (a paper ingested twice,
    # or two entries OpenAlex merged): every one of them receives the id's
    # references, and so each couples with the others at full reference count.
    id_to_rows: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        oid = str(row.get("openalex_id") or "").strip()
        if oid.startswith(OPENALEX_PREFIX):
            id_to_rows[oid].append(i)
    with_id = sum(len(idx) for idx in id_to_rows.values())
    printer(f"Papers: {n}, with OpenAlex ID: {with_id} "
            f"({len(id_to_rows)} distinct), without: {n - with_id}")
    shared = {oid: idx for oid, idx in id_to_rows.items() if len(idx) > 1}
    if shared:
        printer(f"  {len(shared)} OpenAlex id(s) shared by "
                f"{sum(len(idx) for idx in shared.values())} papers — each "
                "receives the id's references:")
        for oid, idx in sorted(shared.items()):
            names = ", ".join(str(rows[i].get(paper_identity.ID_COLUMN) or f"row {i}")
                              for i in idx)
            printer(f"    {oid}: {names}")
    openalex_client.warn_unfinished_lookup(rows, printer)
    printer(f"Reference rows loaded: {len(refs_df)}")

    # One reference list per id: the union over duplicate rows of an older
    # output, which listed an id once per paper carrying it.
    refs_by_id: dict[str, set[str]] = defaultdict(set)
    status_by_id: dict[str, str] = {}
    has_status = "status" in refs_df.columns
    for _, row in refs_df.iterrows():
        oid = str(row["openalex_id"]).strip()
        if oid not in id_to_rows:
            continue
        refs = [r.strip() for r in str(row["references"]).split("|") if r.strip()]
        refs_by_id[oid].update(refs)
        status = str(row["status"]).strip() if has_status else ""
        if not has_status:
            status = "ok" if refs else ""
        if status_by_id.get(oid) != "ok":
            status_by_id[oid] = status
    _report_reference_gaps(id_to_rows, status_by_id, printer)

    # Build: cited_work → list of paper indices that cite it (inverted index)
    inverted: dict[str, list[int]] = defaultdict(list)
    total_refs = 0
    for oid, refs in refs_by_id.items():
        for idx in id_to_rows[oid]:
            for ref in refs:
                inverted[ref].append(idx)
            total_refs += len(refs)

    printer(f"Unique cited works: {len(inverted)}, total reference links: {total_refs}")

    # Compute coupling scores via inverted index
    # For each cited work shared by k papers, add 1 to all k*(k-1)/2 pairs
    coupling: dict[tuple[int, int], int] = defaultdict(int)
    for citers in inverted.values():
        if len(citers) < 2:
            continue
        citers_sorted = sorted(set(citers))
        for a in range(len(citers_sorted)):
            for b in range(a + 1, len(citers_sorted)):
                coupling[(citers_sorted[a], citers_sorted[b])] += 1

    printer(f"Non-zero pairs: {len(coupling)}")

    # Statistics
    scores = np.array(list(coupling.values()))
    if len(scores):
        printer(f"Coupling scores — min: {scores.min()}, max: {scores.max()}, "
                f"mean: {scores.mean():.2f}, median: {np.median(scores):.1f}")
        for thr in [1, 2, 3, 5, 10, 20]:
            printer(f"  pairs with score >= {thr:2d}: {(scores >= thr).sum()}")

    # Build sparse matrix
    mat_rows, cols, data = [], [], []
    for (i, j), s in coupling.items():
        mat_rows += [i, j]
        cols += [j, i]
        data += [s, s]
    mat = sp.csr_matrix((data, (mat_rows, cols)), shape=(n, n))
    return mat, coupling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    papers, source = load_papers(CFG)
    print(f"Row order from {source}")
    paper_ids = [str(row[paper_identity.ID_COLUMN]).strip() for row in papers]

    mat, coupling = coupling_matrix(papers, load_references(CFG))

    CFG.ensure_output_dir()
    # The old record goes before the matrix is replaced, and the new one is
    # written after it in this same run: a run that dies in between leaves an
    # unrecorded matrix, which the guard refuses.
    alignment.discard_build_record(CFG, "coupling_npz")
    sp.save_npz(OUTPUT_NPZ, mat)
    record = alignment.write_build_record(CFG, "coupling_npz", paper_ids,
                                          source=source)
    print(f"\nWritten {OUTPUT_NPZ}  (shape {mat.shape}, {len(coupling)} unique pairs)")
    print(f"Written {record}")
    print(f"  row i ↔ {paper_identity.ID_COLUMN} of row i of {source}")

    # Save readable CSV (upper triangle only, sorted by score)
    pairs = sorted(coupling.items(), key=lambda x: -x[1])
    pair_rows = [{"idx_i": i, "idx_j": j,
                  f"{paper_identity.ID_COLUMN}_i": paper_ids[i],
                  f"{paper_identity.ID_COLUMN}_j": paper_ids[j],
                  "score": s,
                  "title_i": papers[i].get("title", ""),
                  "title_j": papers[j].get("title", "")}
                 for (i, j), s in pairs]
    pd.DataFrame(pair_rows, columns=[
        "idx_i", "idx_j", f"{paper_identity.ID_COLUMN}_i",
        f"{paper_identity.ID_COLUMN}_j", "score", "title_i", "title_j",
    ]).to_csv(OUTPUT_CSV, index=False)
    print(f"Written {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
