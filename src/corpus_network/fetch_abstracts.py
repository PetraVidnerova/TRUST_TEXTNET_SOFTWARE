"""
Fill in missing abstracts in the source bibliographic export from OpenAlex.

For every row whose abstract column is empty, look the work up in OpenAlex
(by DOI when available, otherwise by title + year + author) and reconstruct
the abstract from OpenAlex's `abstract_inverted_index`.

Which export is read, which columns carry abstract/DOI/title/year/author, where
the result is written, and which contact address identifies us to OpenAlex all
come from the corpus configuration (see corpus_config.py).

Output: the configured "source with abstracts" artifact — same schema as the
input, with newly found abstracts written into the abstract column. Rows that
already had an abstract are copied through unchanged.

Usage:
    uv run python3 -m corpus_network.fetch_abstracts
    uv run python3 -m corpus_network.fetch_abstracts --config other_corpus.toml
"""
import argparse
import csv
import re
import time
import requests
from tqdm import tqdm

from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()

# API key is optional — OpenAlex's polite pool only needs a mailto contact.
API_KEY = CFG.openalex_api_key

BASE = "https://api.openalex.org"

INPUT  = CFG.source_path
OUTPUT = CFG.artifact("source_with_abstracts")

# Source columns supplying the fields this stage needs.
COL_ABSTRACT = CFG.field("abstract")
COL_DOI      = CFG.field("doi")
COL_TITLE    = CFG.field("title")
COL_YEAR     = CFG.field("year")
COL_AUTHORS  = CFG.field("authors")

DELAY = float(CFG.get("openalex.request_delay", 0.1))


def _headers() -> dict:
    """User-Agent carrying the configured contact (OpenAlex polite pool).

    Reading the contact here means a stage that needs it refuses before it
    issues a single request when none is configured.
    """
    return {"User-Agent": CFG.openalex_user_agent()}


def _params(**extra) -> dict:
    """Request params, adding api_key only when one is configured."""
    if API_KEY:
        extra["api_key"] = API_KEY
    return extra


def reconstruct_abstract(inverted_index: dict | None) -> str:
    """Rebuild plain-text abstract from OpenAlex's inverted index."""
    if not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(word for _, word in positions)


def get_by_doi(doi: str) -> str:
    """Return reconstructed abstract for a DOI, or '' on failure."""
    url = f"{BASE}/works/https://doi.org/{doi}"
    try:
        r = requests.get(url, headers=_headers(),
                         params=_params(select="abstract_inverted_index"),
                         timeout=15)
        if r.status_code == 200:
            return reconstruct_abstract(r.json().get("abstract_inverted_index"))
    except Exception:
        pass
    return ""


def search_by_title(title: str, year: str, authors: str) -> str:
    """Search OpenAlex by title, verify with year/author, return abstract or ''."""
    title_clean = re.sub(r"['‘’“”]", "", title).strip()
    if not title_clean:
        return ""

    params = _params(
        filter=f"display_name.search:{title_clean}",
        select="display_name,publication_year,authorships,abstract_inverted_index",
        per_page=5,
    )
    try:
        r = requests.get(f"{BASE}/works", headers=_headers(), params=params, timeout=15)
    except Exception:
        return ""
    if r.status_code != 200:
        return ""

    results = r.json().get("results", [])
    if not results:
        return ""

    title_lower = title_clean.lower()
    year_int = int(year) if year.isdigit() else None
    first_author_surname = authors.split(",")[0].strip().lower() if authors else ""

    for work in results:
        cand_title = (work.get("display_name") or "").lower()
        cand_year = work.get("publication_year")

        title_match = (
            title_lower == cand_title
            or title_lower in cand_title
            or cand_title in title_lower
        )
        year_match = (year_int is None) or (cand_year == year_int)

        author_match = not first_author_surname
        for auth in work.get("authorships", []):
            name = (auth.get("author", {}).get("display_name") or "").lower()
            if first_author_surname and first_author_surname in name:
                author_match = True
                break

        # Require title match plus at least one corroborating signal.
        if title_match and (year_match or author_match):
            return reconstruct_abstract(work.get("abstract_inverted_index"))

    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    # Refuse before any request when OpenAlex has nobody to contact.
    try:
        CFG.openalex_contact
    except corpus_config.ConfigError as exc:
        corpus_config.fail(str(exc))

    with open(INPUT, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    missing = [r for r in rows if not (r.get(COL_ABSTRACT) or "").strip()]
    print(f"{len(rows)} rows, {len(missing)} missing abstracts")

    found = 0
    CFG.ensure_output_dir()
    with open(OUTPUT, "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()

        bar = tqdm(rows, unit="row", desc="Filling")
        for row in bar:
            if not (row.get(COL_ABSTRACT) or "").strip():
                doi = (row.get(COL_DOI) or "").strip()
                abstract = ""
                method = ""
                if doi:
                    abstract = get_by_doi(doi)
                    if abstract:
                        method = "doi"
                if not abstract:
                    abstract = search_by_title(
                        (row.get(COL_TITLE) or "").strip(),
                        (row.get(COL_YEAR) or "").strip(),
                        (row.get(COL_AUTHORS) or "").strip(),
                    )
                    if abstract:
                        method = "title"
                if abstract:
                    row[COL_ABSTRACT] = abstract
                    found += 1
                    bar.set_postfix(found=found, via=method)
                time.sleep(DELAY)
            writer.writerow(row)

    print(f"\nDone. Filled {found}/{len(missing)} missing abstracts.")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
