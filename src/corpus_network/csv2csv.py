"""
Convert the source bibliographic export into the canonical corpus CSV.

Which export is read, which columns supply which canonical field, and where the
result is written all come from the corpus configuration (see corpus_config.py);
nothing here is specific to any one corpus or reference manager.

This is also where every paper's identity is established.  The source column
named by [source.fields].key becomes the canonical `paper_id` column, which
travels with the paper through the index, the cluster table and the exports.  A
row with no identifier, or two rows sharing one, stops the run: the alternative
is to fall back on row position, and a position is not an identity.

Usage:
    uv run python3 -m corpus_network.csv2csv
    uv run python3 -m corpus_network.csv2csv --config other_corpus.toml
"""
import argparse
import csv
import os

from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

# Prefer the abstract-backfilled export when fetch_abstracts.py has produced
# one; otherwise ingest the raw source export directly.
ZOTERO_IN = CFG.artifact("source_with_abstracts")
CSV_OUT   = CFG.artifact("canonical")

FIELDS = corpus_config.CANONICAL_FIELDS


def convert(row, mapping):
    """Map one source row onto the canonical schema."""
    return {field: (row.get(mapping[field], "") or "").strip() for field in FIELDS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    source = ZOTERO_IN if os.path.exists(ZOTERO_IN) else CFG.source_path
    if not os.path.exists(source):
        corpus_config.fail(
            f"source export not found: {source} "
            "(set [source].path in the corpus configuration)")

    try:
        mapping = {field: CFG.field(field) for field in FIELDS}
    except corpus_config.ConfigError as exc:
        # Most importantly [source.fields].key: without it there is no identity
        # to assign, and ingest must refuse rather than number the rows.
        corpus_config.fail(str(exc))

    id_column = mapping[corpus_config.PAPER_ID_FIELD]

    print(f"Reading {source}...")
    if source == ZOTERO_IN:
        print(f"  abstract backfill used: {ZOTERO_IN} is the source export with "
              "missing abstracts filled in by fetch_abstracts.py")
    else:
        print(f"  abstract backfill not used: {ZOTERO_IN or '(none configured)'} "
              "does not exist (fetch_abstracts.py has not run — it is optional "
              "and needs network access); reading the source export as it is")
    with open(source, newline="", encoding="utf-8-sig") as fin:
        reader = csv.DictReader(fin)
        # The identifier column is the one whose absence cannot be a warning:
        # without it every row would come out blank and the refusal below would
        # blame the rows rather than the mapping.
        if reader.fieldnames and id_column not in reader.fieldnames:
            corpus_config.fail(
                f"{source}: no column {id_column!r} — it is mapped as "
                f"[source.fields].key and supplies every paper's identifier. "
                f"The export's columns are: {', '.join(reader.fieldnames)}")
        missing = [f for f in FIELDS
                   if reader.fieldnames and mapping[f] not in reader.fieldnames]
        if missing:
            print("  warning: source has no column for "
                  + ", ".join(f"{f} ({mapping[f]!r})" for f in missing))
        rows, lines = [], []
        for raw in reader:
            rows.append(convert(raw, mapping))
            # The real file line, not row number + 2: an abstract containing a
            # newline makes one record span several lines.
            lines.append(reader.line_num)

    # Identity first: nothing is written until every paper has a unique one.
    try:
        ids = paper_identity.validate_ids(rows, source_column=id_column,
                                          lines=lines)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(f"{source}: {exc}")
    print(f"  {len(set(ids))} unique identifiers from column {id_column!r}")

    CFG.ensure_output_dir()
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written {len(rows)} rows to {CSV_OUT}")


if __name__ == "__main__":
    main()
