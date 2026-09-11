"""
Convert the source bibliographic export into the canonical corpus CSV.

Which export is read, which columns supply which canonical field, and where the
result is written all come from the corpus configuration (see corpus_config.py);
nothing here is specific to any one corpus or reference manager.

Usage:
    uv run python3 csv2csv.py
    uv run python3 csv2csv.py --config other_corpus.toml
"""
import argparse
import csv

import corpus_config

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

    import os
    source = ZOTERO_IN if os.path.exists(ZOTERO_IN) else CFG.source_path
    if not os.path.exists(source):
        corpus_config.fail(
            f"source export not found: {source} "
            "(set [source].path in the corpus configuration)")

    mapping = {field: CFG.field(field) for field in FIELDS}

    print(f"Reading {source}...")
    with open(source, newline="", encoding="utf-8-sig") as fin:
        reader = csv.DictReader(fin)
        missing = [f for f in FIELDS
                   if reader.fieldnames and mapping[f] not in reader.fieldnames]
        if missing:
            print("  warning: source has no column for "
                  + ", ".join(f"{f} ({mapping[f]!r})" for f in missing))
        rows = [convert(r, mapping) for r in reader]

    CFG.ensure_output_dir()
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Written {len(rows)} rows to {CSV_OUT}")


if __name__ == "__main__":
    main()
