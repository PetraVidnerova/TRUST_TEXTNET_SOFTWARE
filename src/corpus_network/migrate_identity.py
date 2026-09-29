"""
Attach stable identifiers to artifacts produced before identity existed.

Everything downstream of ingest used to know a paper only by its row number.
This gives the tables already on disk a `paper_id` column without recomputing
anything: no embedding array, no coupling matrix and no adapter is read or
written, and no model is loaded.

Identifiers are never attached on trust.  The source export is re-read, its
identifiers validated, and each table is verified row-for-row against it on
title and DOI before the column is added.  On any mismatch the run stops and
reports: the arrays beside these tables are addressed by row order, so writing a
differently ordered table over one of them would misattribute every paper.

The index is regenerated from the corpus table rather than backfilled
positionally, so its identifiers come from ingest, and is likewise verified
against the index already on disk before replacing it.

Each table is backed up once, to <name>.pre_identity.csv, before its first
rewrite.  Running the migration again is a no-op in content: the same
identifiers are re-derived and written, and the backups are left as they were.

Usage:
    uv run python3 -m corpus_network.migrate_identity            # migrate in place
    uv run python3 -m corpus_network.migrate_identity --check    # report only, write nothing
    uv run python3 -m corpus_network.migrate_identity --config other_corpus.toml
"""
import argparse
import csv
import os
import shutil

from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

ID = paper_identity.ID_COLUMN

# Corpus tables that carry the canonical fields and so can take the identifier
# column directly.  Absent ones are skipped: every stage is optional.
CORPUS_TABLES = ["canonical", "openalex", "keywords", "annotations"]
# Index CSVs, one per representation space.  All share one schema and one row
# order; each is rebuilt from the corpus table and verified before replacement.
INDEX_TABLES = ["index", "lexical_index"]
# Derived tables that get the identifier attached but keep their own columns.
DERIVED_TABLES = ["clusters"]
# Artifacts this migration deliberately does not touch, and the step that
# refreshes each.  They are derived from the tables above rather than carrying
# identity themselves, so attaching a column to them would be guesswork —
# regenerating them is cheap and exact.  Reported rather than left implied: a
# migration that says nothing about them reads as though nothing is stale.
LEAVES_STALE = [
    ("coupling_csv", "compute_coupling.py"),
    ("paper_pages_dir", "export_paper_pages.py"),
    ("graph_html", "export_html.py"),
]

BACKUP_SUFFIX = ".pre_identity.csv"


def backup_path(path: str) -> str:
    root, _ = os.path.splitext(path)
    return root + BACKUP_SUFFIX


def write_csv(path: str, fieldnames, rows, *, check: bool) -> None:
    """Atomically replace ``path``, backing the original up once beforehand."""
    if check:
        return
    original = backup_path(path)
    if os.path.exists(path) and not os.path.exists(original):
        shutil.copy2(path, original)
        print(f"    backed up → {original}")
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    os.replace(tmp, path)


def source_identity():
    """Identifiers, titles and DOIs from the source export, in source order."""
    backfilled = CFG.artifact("source_with_abstracts")
    path = backfilled if os.path.exists(backfilled) else CFG.source_path
    if not os.path.exists(path):
        corpus_config.fail(
            f"source export not found: {path} "
            "(set [source].path in the corpus configuration)")

    # Every column the row-for-row comparison keys on, mapped back to this
    # export's own column names.  All of them, or a table that has them would
    # be compared against blanks and mismatch on every row.
    try:
        id_column = CFG.id_source_column
        key_columns = {field: CFG.field(field)
                       for field in paper_identity.VERIFY_COLUMNS}
    except corpus_config.ConfigError as exc:
        corpus_config.fail(str(exc))

    rows = paper_identity.read_table(path)
    canonical = [{ID: (row.get(id_column) or "").strip(),
                  **{field: (row.get(column) or "").strip()
                     for field, column in key_columns.items()}}
                 for row in rows]
    try:
        paper_identity.validate_ids(canonical, source_column=id_column)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(f"{path}: {exc}")

    print(f"Source: {path} — {len(canonical)} rows, "
          f"{len(canonical)} identifiers from column {id_column!r}")
    return canonical, path


def migrate_corpus_table(key: str, source: list[dict], source_path: str,
                         *, check: bool) -> bool:
    """Add the identifier column to a table carrying the canonical fields."""
    path = CFG.artifact(key)
    if not os.path.exists(path):
        print(f"  {key}: {path} absent — skipped")
        return True

    rows = paper_identity.read_table(path)
    problems = paper_identity.compare_rows(rows, source, left=path,
                                           right=source_path)
    if problems:
        print(paper_identity.describe_problems(
            problems, f"  {path} does not match the source export"))
        return False

    already = all(str(row.get(ID) or "").strip() == source[i][ID]
                  for i, row in enumerate(rows)) if rows else True
    fieldnames = paper_identity.reorder_with_id_first(
        list(rows[0].keys()) if rows else [ID])
    for row, src in zip(rows, source):
        row[ID] = src[ID]
    write_csv(path, fieldnames, rows, check=check)
    print(f"  {key}: {path} — {len(rows)} rows"
          + (" (already carried identifiers)" if already else
             f" gained {ID}"))
    return True


def migrate_index(key: str, source: list[dict], source_path: str,
                  *, check: bool) -> bool:
    """Regenerate an index CSV from the corpus table, verifying it first.

    The index is a projection of the corpus table, so it is rebuilt from those
    rows — identifiers included — rather than having a column bolted on. Both
    the corpus table and the index already on disk are verified first, so the
    replacement can only ever be the same papers in the same order.
    """
    path = CFG.artifact(key)
    if not os.path.exists(path):
        print(f"  {key}: {path} absent — skipped")
        return True

    try:
        rows, from_path = paper_identity.corpus_rows(CFG)
    except paper_identity.IdentityError as exc:
        print(f"  {key}: {exc}")
        return False

    problems = paper_identity.compare_rows(rows, source, left=from_path,
                                           right=source_path)
    if problems:
        print(paper_identity.describe_problems(
            problems, f"  {from_path} does not match the source export"))
        return False

    for row, src in zip(rows, source):
        row[ID] = src[ID]
    rebuilt = paper_identity.index_rows(rows)

    problems = paper_identity.verify_index(path, rebuilt)
    if problems:
        print(paper_identity.describe_problems(
            problems, f"  index rebuilt from {from_path} does not match {path}"))
        return False

    write_csv(path, paper_identity.INDEX_FIELDS, rebuilt, check=check)
    print(f"  {key}: {path} — {len(rebuilt)} rows rebuilt from {from_path}, "
          "no array read or written")
    return True


def migrate_derived_table(key: str, source: list[dict], source_path: str,
                          *, check: bool) -> bool:
    """Attach identifiers to a derived table, verifying its order first."""
    path = CFG.artifact(key)
    if not os.path.exists(path):
        print(f"  {key}: {path} absent — skipped")
        return True

    rows = paper_identity.read_table(path)
    problems = paper_identity.compare_rows(rows, source, left=path,
                                           right=source_path)
    if problems:
        print(paper_identity.describe_problems(
            problems, f"  {path} does not match the source export"))
        return False

    already = all(str(row.get(ID) or "").strip() == source[i][ID]
                  for i, row in enumerate(rows)) if rows else True
    fieldnames = paper_identity.reorder_with_id_first(
        list(rows[0].keys()) if rows else [ID], after=("row_index",))
    for row, src in zip(rows, source):
        row[ID] = src[ID]
    write_csv(path, fieldnames, rows, check=check)
    print(f"  {key}: {path} — {len(rows)} rows"
          + (" (already carried identifiers)" if already else f" gained {ID}"))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--check", action="store_true",
                        help="verify and report only; write nothing")
    args = parser.parse_args()

    if args.check:
        print("Checking only — nothing will be written.\n")

    source, source_path = source_identity()

    def refuse():
        corpus_config.fail(
            "migration stopped: the artifact above could not be verified "
            "against the source export. Nothing further was written.")

    # Stop at the first failure. Carrying on would back up and rewrite the later
    # tables, which the closing message promises did not happen — and a table
    # that fails verification usually means the whole set is suspect.
    print("\nCorpus tables:")
    for key in CORPUS_TABLES:
        if not migrate_corpus_table(key, source, source_path, check=args.check):
            refuse()

    print("\nIndex CSVs:")
    for key in INDEX_TABLES:
        if not migrate_index(key, source, source_path, check=args.check):
            refuse()

    print("\nDerived tables:")
    for key in DERIVED_TABLES:
        if not migrate_derived_table(key, source, source_path, check=args.check):
            refuse()

    stale = [(CFG.artifact(key), how) for key, how in LEAVES_STALE
             if os.path.exists(CFG.artifact(key))]
    if stale:
        print("\nLeft stale on purpose — regenerate these to pick the "
              f"{ID} column up:")
        for path, how in stale:
            stage = os.path.splitext(how)[0]
            print(f"  {path} — uv run python3 -m corpus_network.{stage}")

    print("\nDone. No .npy, .npz or adapter directory was read or written.")
    if args.check:
        print("(--check: no file was modified.)")


if __name__ == "__main__":
    main()
