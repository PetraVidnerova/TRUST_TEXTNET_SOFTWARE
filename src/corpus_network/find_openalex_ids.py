"""
Find OpenAlex IDs for each entry in the canonical corpus CSV.
Strategy:
  1. If DOI present → look up directly by DOI (reliable)
  2. Else → search by title, verify with author/year match
Output: the configured "openalex" artifact — the canonical CSV with added
columns openalex_id, match_method.  ``match_method`` names the strategy that
found the id, or records why there is none: ``unmatched`` (OpenAlex answered,
nothing matched) or ``failed`` (OpenAlex could not be asked).  Every row of the
corpus is kept either way.

Resumable: the table is checkpointed atomically every 25 queried rows, and a
rerun reuses every settled row of the previous output — joined on
``paper_id``, so a reordered corpus loses nothing — and queries only rows that
are ``failed`` or not yet queried (``unmatched`` too with --retry-unmatched).

Paths, the contact address sent to OpenAlex and the location of the API key all
come from the corpus configuration (see corpus_config.py).

Usage:
    uv run python3 -m corpus_network.find_openalex_ids
    uv run python3 -m corpus_network.find_openalex_ids --config other_corpus.toml
    uv run python3 -m corpus_network.find_openalex_ids --retry-unmatched
"""
import argparse
import csv
import os
import re
import time
from collections import Counter

from tqdm import tqdm

from corpus_network import corpus_config
from corpus_network import openalex_client
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

BASE = openalex_client.BASE

INPUT  = CFG.artifact("canonical")
OUTPUT = CFG.artifact("openalex")

DELAY = openalex_client.request_delay(CFG)

# Outcomes recorded in ``match_method`` besides the matching strategy that
# found the id.  ``unmatched``: OpenAlex answered and nothing matched — settled,
# re-queried only with --retry-unmatched.  ``failed``: OpenAlex could not be
# asked (retries exhausted, network down) — re-queried on every run.  A blank
# ``match_method`` with no id is a row not yet queried.
UNMATCHED = "unmatched"
FAILED = "failed"
OUTCOME_COLUMNS = ["openalex_id", "match_method"]

# Rows queried between atomic checkpoints of the output table.
CHECKPOINT_EVERY = 25


def _get(url: str, params: dict | None = None, timeout: int = 15):
    """One request through the shared client; a Response, or None on failure."""
    return openalex_client.get(CFG, url, params, timeout)


def get_by_doi(doi: str) -> tuple[str, bool]:
    """``(openalex_id, failed)`` for a DOI.

    ``failed`` is True unless OpenAlex answered: a DOI it does not know
    (404/410) is an answer; any other non-200 (e.g. a rejected key) is not.
    """
    url = f"{BASE}/works/https://doi.org/{doi}"
    r = _get(url, timeout=15)
    if r is None:
        return "", True
    if r.status_code == 200:
        return str(r.json().get("id") or ""), False
    if r.status_code in (404, 410):
        return "", False
    return "", True       # e.g. 400/401/403: not an answer about the DOI


def search_by_title(title: str, year: str, authors: str) -> tuple[str, str, bool]:
    """
    Search OpenAlex by title. Return (openalex_id, match_method, failed); the
    id and method are '' when no candidate matched.  ``failed`` is True only
    when the search could not be made.
    Tries exact title match first, then fuzzy.
    """
    # Clean title for search
    title_clean = re.sub(r"['\u2018\u2019\u201c\u201d]", "", title).strip()

    params = {
        "filter": f"display_name.search:{title_clean}",
        "select": "id,display_name,publication_year,authorships",
        "per_page": 5,
    }
    r = _get(f"{BASE}/works", params=params, timeout=15)
    if r is None:
        return "", "", True
    if r.status_code != 200:
        return "", "", True

    results = r.json().get("results", [])
    if not results:
        return "", "", False

    # Score candidates
    title_lower = title_clean.lower()
    year_int = int(year) if year.isdigit() else None

    # Extract first author surname for matching
    first_author_surname = ""
    if authors:
        first_author_surname = authors.split(",")[0].strip().lower()

    best_id = ""
    best_method = ""

    for work in results:
        cand_title = (work.get("display_name") or "").lower()
        cand_year = work.get("publication_year")

        # Check title similarity (simple: one contains the other, or close enough)
        title_match = (
            title_lower == cand_title
            or title_lower in cand_title
            or cand_title in title_lower
        )

        year_match = (year_int is None) or (cand_year == year_int)

        # Check first author
        author_match = False
        if first_author_surname:
            for auth in work.get("authorships", []):
                name = (auth.get("author", {}).get("display_name") or "").lower()
                if first_author_surname in name:
                    author_match = True
                    break
        else:
            author_match = True  # no author to check

        if title_match and year_match and author_match:
            best_id = work["id"]
            best_method = "title+year+author"
            break
        elif title_match and year_match and not best_id:
            best_id = work["id"]
            best_method = "title+year"
        elif title_match and author_match and not best_id:
            best_id = work["id"]
            best_method = "title+author"
        elif title_match and not best_id:
            best_id = work["id"]
            best_method = "title"

    return best_id, best_method, False


def look_up(row: dict) -> tuple[str, str]:
    """Query OpenAlex for one corpus row: ``(openalex_id, match_method)``.

    ``match_method`` is the strategy that found the id, or :data:`UNMATCHED`
    when every lookup was answered and none matched, or :data:`FAILED` when
    nothing matched and at least one lookup could not be made.
    """
    doi = (row.get("doi") or "").strip()
    title = (row.get("title") or "").strip()
    year = (row.get("year") or "").strip()
    authors = (row.get("authors") or "").strip()

    failed = False
    if doi:
        openalex_id, doi_failed = get_by_doi(doi)
        if openalex_id:
            return openalex_id, "doi"
        failed |= doi_failed
    if title:
        openalex_id, method, title_failed = search_by_title(title, year, authors)
        if openalex_id:
            return openalex_id, method
        failed |= title_failed
    return "", FAILED if failed else UNMATCHED


def settled_outcome(previous: dict | None, row: dict, *,
                    retry_unmatched: bool) -> tuple[str, str] | None:
    """The previous run's outcome for ``row`` if it need not be queried again.

    A matched id is settled; so is ``unmatched`` unless ``retry_unmatched``.
    ``failed`` and blank (never queried, or a legacy row whose outcome was not
    recorded) are not.  A row whose DOI or title changed since is re-queried: the
    old answer was to a different question.
    """
    if previous is None:
        return None
    for column in ("doi", "title"):
        if (previous.get(column) or "").strip() != (row.get(column) or "").strip():
            return None
    openalex_id = (previous.get("openalex_id") or "").strip()
    method = (previous.get("match_method") or "").strip()
    if openalex_id:
        return openalex_id, method
    if method == UNMATCHED and not retry_unmatched:
        return "", UNMATCHED
    return None


def load_previous(path: str) -> dict[str, dict]:
    """The previous output, keyed by ``paper_id``; empty when there is none."""
    if not os.path.exists(path):
        return {}
    previous = paper_identity.read_table(path)
    if previous and paper_identity.ID_COLUMN not in previous[0]:
        print(f"  {path} carries no {paper_identity.ID_COLUMN!r} column — "
              "its rows cannot be matched to papers, so every row is re-queried")
        return {}
    return {str(r.get(paper_identity.ID_COLUMN) or "").strip(): r
            for r in previous if str(r.get(paper_identity.ID_COLUMN) or "").strip()}


def write_table(path: str, rows: list[dict], fieldnames: list[str],
                outcomes: list[tuple[str, str] | None]) -> None:
    """Write every corpus row, in corpus order, atomically.

    A row not yet queried is written with a blank id and outcome, so the table
    is always complete — downstream stages read it as the corpus table — and a
    resumed run knows to query it.
    """
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row, outcome in zip(rows, outcomes):
            openalex_id, method = outcome or ("", "")
            writer.writerow({**row, "openalex_id": openalex_id,
                             "match_method": method})
    os.replace(tmp, path)


def summarise(outcomes: list[tuple[str, str] | None], queried: int,
              printer=print) -> None:
    methods = Counter(method for _, method in filter(None, outcomes))
    matched = sum(1 for o in outcomes if o and o[0])
    printer(f"\nDone. {matched}/{len(outcomes)} entries matched "
            f"({queried} freshly queried this run).")
    by_method = ", ".join(f"{m}: {n}" for m, n in sorted(methods.items())
                          if m not in (UNMATCHED, FAILED))
    if by_method:
        printer(f"  matched by — {by_method}")
    printer(f"  unmatched (OpenAlex has no candidate): {methods.get(UNMATCHED, 0)}"
            + (" — re-query with --retry-unmatched" if methods.get(UNMATCHED) else ""))
    printer(f"  failed (OpenAlex could not be asked): {methods.get(FAILED, 0)}"
            + (" — re-run to retry them" if methods.get(FAILED) else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--retry-unmatched", action="store_true",
                        help="also re-query rows a previous run recorded as "
                             f"'{UNMATCHED}'")
    args = parser.parse_args()

    # Refuse before any request when OpenAlex has nobody to contact.
    try:
        CFG.openalex_contact
    except corpus_config.ConfigError as exc:
        corpus_config.fail(str(exc))

    rows = paper_identity.read_table(INPUT)
    gap = paper_identity.id_gap(rows, INPUT)
    if gap:
        corpus_config.fail(f"{gap} — a lookup cannot be resumed without "
                           "identifiers; re-run csv2csv.py")

    fieldnames = list(rows[0].keys()) + [c for c in OUTCOME_COLUMNS
                                          if c not in rows[0]]

    # Resume: reuse every settled outcome of a previous run, joined on paper_id
    # so a reordered corpus loses nothing; query only the rest.
    previous = load_previous(OUTPUT)
    outcomes: list[tuple[str, str] | None] = [
        settled_outcome(previous.get(str(row[paper_identity.ID_COLUMN]).strip()),
                        row, retry_unmatched=args.retry_unmatched)
        for row in rows]
    reused = sum(1 for o in outcomes if o is not None)
    if previous:
        print(f"Resuming — {reused} of {len(rows)} entries already settled, "
              "querying the rest")

    # Every write goes to a temp file that atomically replaces OUTPUT, so an
    # interrupted run never truncates the table resume reads from.
    CFG.ensure_output_dir()
    queried = 0
    matched = sum(1 for o in outcomes if o and o[0])
    bar = tqdm(range(len(rows)), unit="entry", desc="Looking up")
    for i in bar:
        if outcomes[i] is not None:
            continue
        outcomes[i] = look_up(rows[i])
        queried += 1
        if outcomes[i][0]:
            matched += 1
        bar.set_postfix(found=matched, method=outcomes[i][1])
        if queried % CHECKPOINT_EVERY == 0:
            write_table(OUTPUT, rows, fieldnames, outcomes)
        # Polite rate limit: ~10 req/s max, OpenAlex allows more but be nice
        time.sleep(DELAY)

    write_table(OUTPUT, rows, fieldnames, outcomes)
    summarise(outcomes, queried)
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
