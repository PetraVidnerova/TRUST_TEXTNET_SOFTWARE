"""
Fetch referenced_works for each OpenAlex work the corpus is matched to.

Input: the corpus table the embeddings and the coupling matrix are built from
(``paper_identity.corpus_rows`` — the OpenAlex-enriched table written by
``find_openalex_ids.py``), so this stage runs straight after the lookup and
depends on nothing downstream of it.

Output: the configured "references" artifact, one row per distinct OpenAlex id
(papers sharing an id share its row):
  columns: openalex_id, references (pipe-separated referenced OpenAlex IDs),
           status — ``ok`` (fetched; an empty list means the work cites
           nothing OpenAlex knows), ``not_found`` (OpenAlex has no such work)
           or ``failed`` (OpenAlex could not be asked).

Resumable: progress is checkpointed atomically every 25 fetched rows, and a
rerun skips ids already ``ok`` or ``not_found``.  ``failed`` ids are fetched
again, and so are rows of an older output that carry an empty list and no
status — whether they failed or cite nothing was never recorded.

Paths, the contact address sent to OpenAlex and the location of the API key all
come from the corpus configuration (see corpus_config.py).

Usage:
    uv run python3 -m corpus_network.fetch_references
    uv run python3 -m corpus_network.fetch_references --config other_corpus.toml
"""
import argparse
import os
import time
from collections import Counter

import pandas as pd
from tqdm import tqdm

from corpus_network import corpus_config
from corpus_network import openalex_client
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

BASE = openalex_client.BASE
OPENALEX_PREFIX = "https://openalex.org/"

OUTPUT = CFG.artifact("references")
DELAY = openalex_client.request_delay(CFG)

OK = "ok"
NOT_FOUND = "not_found"
FAILED = "failed"
SETTLED = (OK, NOT_FOUND)
COLUMNS = ["openalex_id", "references", "status"]

# Fetched rows between atomic checkpoints of the output table.
CHECKPOINT_EVERY = 25


def fetch_references(openalex_id: str) -> tuple[str, list[str]]:
    """``(status, referenced work ids)`` for one OpenAlex work.

    ``not_found`` for a 404/410 — OpenAlex's answer that the work does not
    exist; ``failed`` when it could not be asked or answered anything else.
    """
    url = f"{BASE}/works/{openalex_client.work_id(openalex_id)}"
    r = openalex_client.get(CFG, url, {"select": "id,referenced_works"}, timeout=15)
    if r is None:
        return FAILED, []
    if r.status_code == 200:
        return OK, list(r.json().get("referenced_works") or [])
    if r.status_code in (404, 410):
        return NOT_FOUND, []
    return FAILED, []


def corpus_ids(cfg) -> tuple[list[str], int, str]:
    """Distinct OpenAlex ids of the corpus in first-appearance order.

    Also the number of papers carrying no id, and the table read.
    """
    try:
        rows, path = paper_identity.corpus_rows(cfg)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))
    if not rows or "openalex_id" not in rows[0]:
        corpus_config.fail(
            f"{path} has no 'openalex_id' column — run find_openalex_ids.py "
            f"first to write {cfg.artifact('openalex')}")
    openalex_client.warn_unfinished_lookup(rows)
    ids, seen, without = [], set(), 0
    for row in rows:
        oid = str(row.get("openalex_id") or "").strip()
        if not oid.startswith(OPENALEX_PREFIX):
            without += 1
            continue
        if oid not in seen:
            seen.add(oid)
            ids.append(oid)
    return ids, without, path


def load_previous(path: str) -> dict[str, dict]:
    """The previous output keyed by OpenAlex id, legacy rows given a status.

    An older output has no ``status`` column: a non-empty list there was
    certainly fetched (``ok``); an empty one may have been a failure and is
    left without a status, so it is fetched again.
    """
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    previous = {}
    for rec in df.to_dict("records"):
        oid = str(rec.get("openalex_id") or "").strip()
        if not oid:
            continue
        refs = str(rec.get("references") or "")
        status = str(rec.get("status") or "").strip()
        if "status" not in df.columns and refs:
            status = OK
        previous[oid] = {"openalex_id": oid, "references": refs, "status": status}
    return previous


def write_table(path: str, rows: list[dict]) -> None:
    """Atomically write progress so an interrupted run can resume."""
    tmp = path + ".tmp"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    # Refuse before any request when OpenAlex has nobody to contact.
    try:
        CFG.openalex_contact
    except corpus_config.ConfigError as exc:
        corpus_config.fail(str(exc))

    ids, without, source = corpus_ids(CFG)
    print(f"Corpus table: {source}")
    print(f"Fetching references for {len(ids)} distinct OpenAlex ids "
          f"({without} papers have no id)…")

    previous = load_previous(OUTPUT)
    results: dict[str, dict] = {}
    todo = []
    for oid in ids:
        prev = previous.get(oid)
        if prev and prev["status"] in SETTLED:
            results[oid] = prev
        else:
            todo.append(oid)
    if previous:
        print(f"  Resuming — {len(results)} already settled, {len(todo)} to fetch")

    CFG.ensure_output_dir()

    def snapshot() -> list[dict]:
        # Settled and freshly fetched rows, plus earlier rows not yet
        # re-fetched (kept as they were), in corpus order.
        out = []
        for oid in ids:
            if oid in results:
                out.append(results[oid])
            elif oid in previous:
                out.append(previous[oid])
        return out

    fetched = 0
    for oid in tqdm(todo):
        status, refs = fetch_references(oid)
        results[oid] = {"openalex_id": oid, "references": "|".join(refs),
                        "status": status}
        fetched += 1
        if fetched % CHECKPOINT_EVERY == 0:       # periodic checkpoint for resume
            write_table(OUTPUT, snapshot())
        time.sleep(DELAY)

    rows = snapshot()
    write_table(OUTPUT, rows)

    counts = Counter(r["status"] for r in rows)
    with_refs = sum(1 for r in rows if r["status"] == OK and r["references"])
    links = sum(len(r["references"].split("|")) for r in rows if r["references"])
    print(f"\nWritten {OUTPUT}  ({fetched} fetched this run)")
    print(f"  ok: {counts.get(OK, 0)} ({with_refs} with references, "
          f"{links} reference links)")
    print(f"  not_found: {counts.get(NOT_FOUND, 0)}")
    print(f"  failed: {counts.get(FAILED, 0)}"
          + (" — re-run to retry them" if counts.get(FAILED) else ""))


if __name__ == "__main__":
    main()
