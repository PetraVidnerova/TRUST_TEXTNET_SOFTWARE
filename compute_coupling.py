"""
Compute bibliographic coupling matrix from fetched OpenAlex references.

Bibliographic coupling score(i, j) = number of references shared by papers i and j.

Row *i* of the coupling matrix is row *i* of the index, hence embedding row *i*:
the matrix is addressed positionally and must stay aligned.  That alignment is
verified against the index by identifier before anything is computed, and the
pair CSV names both papers by identifier as well as by row, so which paper a row
is never has to be inferred.

Output (paths from the corpus configuration):
    "coupling_npz"  — sparse coupling matrix (N×N, scipy CSR), row i = index row i
    "coupling_csv"  — non-zero pairs: idx_i, idx_j, paper_id_i, paper_id_j, score

Usage:
    uv run python3 compute_coupling.py
    uv run python3 compute_coupling.py --config other_corpus.toml
"""
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp
from collections import defaultdict

import corpus_config
import paper_identity

CFG = corpus_config.load_or_exit()

REFERENCES_FILE = CFG.artifact("references")
CLUSTERS_FILE   = CFG.artifact("clusters")
OUTPUT_NPZ      = CFG.artifact("coupling_npz")
OUTPUT_CSV      = CFG.artifact("coupling_csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    # Load paper index (row position → paper_id → openalex_id)
    # dtype: an identifier is an opaque string, and pandas would coerce a
    # numeric one to a number and break every join on it.
    papers = pd.read_csv(
        CLUSTERS_FILE, dtype={paper_identity.ID_COLUMN: str}).fillna("")

    # The matrix is addressed by row, so the table supplying those rows must be
    # the one the arrays were built from.  Verify that by identifier, and refuse
    # rather than emit a matrix whose rows mean something else.
    papers, how, problems = paper_identity.ensure_frame_identity(
        papers, CFG, table=CLUSTERS_FILE)
    if problems:
        corpus_config.fail(paper_identity.describe_problems(
            problems, f"{CLUSTERS_FILE}: cannot confirm coupling-matrix alignment"))
    if how not in (None, "present"):
        print(f"Attached {paper_identity.ID_COLUMN} from {how}")

    paper_ids = [str(v) for v in papers[paper_identity.ID_COLUMN]] \
        if paper_identity.ID_COLUMN in papers.columns else [""] * len(papers)
    n = len(papers)
    id_to_idx = {oid: i for i, oid in enumerate(papers["openalex_id"])
                 if oid.startswith("https://openalex.org/")}
    print(f"Papers: {n}, with OpenAlex ID: {len(id_to_idx)}")

    # Load references
    refs_df = pd.read_csv(REFERENCES_FILE).fillna("")
    print(f"Reference rows loaded: {len(refs_df)}")

    # Build: cited_work → list of paper indices that cite it (inverted index)
    inverted: dict[str, list[int]] = defaultdict(list)
    total_refs = 0
    for _, row in refs_df.iterrows():
        oid = row["openalex_id"]
        if oid not in id_to_idx:
            continue
        idx = id_to_idx[oid]
        refs = [r.strip() for r in str(row["references"]).split("|") if r.strip()]
        for ref in refs:
            inverted[ref].append(idx)
        total_refs += len(refs)

    print(f"Unique cited works: {len(inverted)}, total reference links: {total_refs}")

    # Compute coupling scores via inverted index
    # For each cited work shared by k papers, add 1 to all k*(k-1)/2 pairs
    coupling: dict[tuple[int,int], int] = defaultdict(int)
    for citers in inverted.values():
        if len(citers) < 2:
            continue
        citers_sorted = sorted(set(citers))
        for a in range(len(citers_sorted)):
            for b in range(a + 1, len(citers_sorted)):
                coupling[(citers_sorted[a], citers_sorted[b])] += 1

    print(f"Non-zero pairs: {len(coupling)}")

    # Statistics
    scores = np.array(list(coupling.values()))
    print(f"Coupling scores — min: {scores.min()}, max: {scores.max()}, "
          f"mean: {scores.mean():.2f}, median: {np.median(scores):.1f}")
    for thr in [1, 2, 3, 5, 10, 20]:
        print(f"  pairs with score >= {thr:2d}: {(scores >= thr).sum()}")

    # Build sparse matrix
    rows, cols, data = [], [], []
    for (i, j), s in coupling.items():
        rows += [i, j]
        cols += [j, i]
        data += [s, s]
    mat = sp.csr_matrix((data, (rows, cols)), shape=(n, n))

    CFG.ensure_output_dir()
    sp.save_npz(OUTPUT_NPZ, mat)
    print(f"\nWritten {OUTPUT_NPZ}  (shape {mat.shape}, {len(coupling)} unique pairs)")
    print(f"  row i ↔ {paper_identity.ID_COLUMN} of row i of {CFG.artifact('index')}")

    # Save readable CSV (upper triangle only, sorted by score)
    pairs = sorted(coupling.items(), key=lambda x: -x[1])
    pair_rows = [{"idx_i": i, "idx_j": j,
                  f"{paper_identity.ID_COLUMN}_i": paper_ids[i],
                  f"{paper_identity.ID_COLUMN}_j": paper_ids[j],
                  "score": s,
                  "title_i": papers.iloc[i]["title"],
                  "title_j": papers.iloc[j]["title"]}
                 for (i, j), s in pairs]
    pd.DataFrame(pair_rows).to_csv(OUTPUT_CSV, index=False)
    print(f"Written {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
