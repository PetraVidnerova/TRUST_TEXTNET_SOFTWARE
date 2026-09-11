"""
Find OpenAlex IDs for each entry in the canonical corpus CSV.
Strategy:
  1. If DOI present → look up directly by DOI (reliable)
  2. Else → search by title, verify with author/year match
Output: the configured "openalex" artifact — the canonical CSV with added
columns openalex_id, match_method.

Paths, the contact address sent to OpenAlex and the location of the API key all
come from the corpus configuration (see corpus_config.py).

Usage:
    uv run python3 find_openalex_ids.py
    uv run python3 find_openalex_ids.py --config other_corpus.toml
"""
import argparse
import csv
import time
import re
import requests
from tqdm import tqdm

import corpus_config

CFG = corpus_config.load_or_exit()

# API key is optional — OpenAlex's polite pool only needs a mailto contact.
API_KEY = CFG.openalex_api_key

BASE = "https://api.openalex.org"

INPUT  = CFG.artifact("canonical")
OUTPUT = CFG.artifact("openalex")

MAX_RETRIES = int(CFG.get("openalex.max_retries", 6))
DELAY       = float(CFG.get("openalex.request_delay", 0.1))


def _get(url: str, params: dict | None = None, timeout: int = 15):
    """
    GET with retry/backoff on rate-limit (429) and transient 5xx/network errors.
    Always sends mailto (polite pool) and api_key when available.
    Returns a Response (status 200 or a final non-retryable status), or None if
    every attempt failed.
    """
    params = dict(params or {})
    # Polite pool — avoids aggressive rate limiting. Reading the contact here
    # means the stage refuses before its first request when none is configured.
    params["mailto"] = CFG.openalex_contact
    if API_KEY:
        params["api_key"] = API_KEY

    delay = 1.0
    for _ in range(MAX_RETRIES):
        try:
            r = requests.get(url, headers={"User-Agent": CFG.openalex_user_agent()},
                             params=params, timeout=timeout)
        except requests.RequestException:
            time.sleep(delay)
            delay = min(delay * 2, 30)
            continue
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("Retry-After", delay))
            time.sleep(min(wait, 30))
            delay = min(delay * 2, 30)
            continue
        return r          # 200, or non-retryable (e.g. 404)
    return None


def get_by_doi(doi: str) -> str | None:
    """Return OpenAlex ID for a DOI, or None."""
    url = f"{BASE}/works/https://doi.org/{doi}"
    r = _get(url, timeout=15)
    if r is not None and r.status_code == 200:
        return r.json().get("id", "")
    return None


def search_by_title(title: str, year: str, authors: str) -> tuple[str, str]:
    """
    Search OpenAlex by title. Return (openalex_id, match_method) or ('', '').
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
    if r is None or r.status_code != 200:
        return "", ""

    results = r.json().get("results", [])
    if not results:
        return "", ""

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

    return best_id, best_method


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    # Refuse before any request when OpenAlex has nobody to contact.
    try:
        CFG.openalex_contact
    except corpus_config.ConfigError as exc:
        corpus_config.fail(str(exc))

    with open(INPUT, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    fieldnames = list(rows[0].keys()) + ["openalex_id", "match_method"]

    # Resume: reuse already-matched ids from a previous run so we only re-query
    # the rows that are still missing (recovers rate-limited failures cheaply).
    prev = {}
    if os.path.exists(OUTPUT):
        with open(OUTPUT, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                oid = (r.get("openalex_id") or "").strip()
                if oid:
                    key = (r.get("doi", "").strip(), r.get("title", "").strip())
                    prev[key] = (oid, r.get("match_method", "").strip())
        print(f"Resuming — {len(prev)} entries already matched, retrying the rest")

    found = 0
    retried = 0
    # Write to a temp file and atomically replace, so an interrupted run can never
    # truncate/destroy the existing OUTPUT (which resume above reads from).
    CFG.ensure_output_dir()
    tmp = OUTPUT + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()

        bar = tqdm(rows, unit="entry", desc="Looking up")
        for row in bar:
            doi = row.get("doi", "").strip()
            title = row.get("title", "").strip()
            year = row.get("year", "").strip()
            authors = row.get("authors", "").strip()

            cached = prev.get((doi, title))
            if cached:
                row["openalex_id"], row["match_method"] = cached
                found += 1
                writer.writerow(row)
                bar.set_postfix(found=found, method="cached")
                continue

            openalex_id = ""
            match_method = ""

            if doi:
                openalex_id = get_by_doi(doi) or ""
                if openalex_id:
                    match_method = "doi"

            if not openalex_id and title:
                openalex_id, match_method = search_by_title(title, year, authors)

            if openalex_id:
                found += 1

            row["openalex_id"] = openalex_id
            row["match_method"] = match_method
            writer.writerow(row)
            retried += 1

            bar.set_postfix(found=found, method=match_method or "-")

            # Polite rate limit: ~10 req/s max, OpenAlex allows more but be nice
            time.sleep(DELAY)

    os.replace(tmp, OUTPUT)
    print(f"\nDone. {found}/{len(rows)} entries matched ({retried} freshly queried this run).")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
