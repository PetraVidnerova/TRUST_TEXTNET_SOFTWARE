"""
Fetch referenced_works for each paper that has an OpenAlex ID.

Output: ArtCon_references.csv
  columns: openalex_id, references (pipe-separated list of referenced OpenAlex IDs)

Usage:
    uv run python3 fetch_references.py
"""
import csv
import os
import time
import requests
import pandas as pd
from tqdm import tqdm

# API key is optional — OpenAlex's polite pool only needs a mailto contact.
try:
    with open("openalex_api_key.txt") as f:
        API_KEY = f.read().strip()
except FileNotFoundError:
    API_KEY = None

EMAIL   = "petra@cs.cas.cz"
BASE    = "https://api.openalex.org"
HEADERS = {"User-Agent": f"AbstractFetcher/1.0 (mailto:{EMAIL})"}

INPUT   = "ArtCon_clusters.csv"
OUTPUT  = "ArtCon_references.csv"

DELAY   = 0.1   # seconds between requests (polite pool allows ~10 req/s)
MAX_RETRIES = 6


def fetch_references(openalex_id: str) -> list[str]:
    """Return list of referenced OpenAlex work IDs, or [] on failure.

    Retries with backoff on rate-limit (429) and transient 5xx/network errors,
    honouring Retry-After. Always sends mailto (polite pool) + api_key if present.
    """
    work_id = openalex_id.rstrip("/").split("/")[-1]
    url = f"{BASE}/works/{work_id}"
    params = {"select": "id,referenced_works", "mailto": EMAIL}
    if API_KEY:
        params["api_key"] = API_KEY

    delay = 1.0
    for _ in range(MAX_RETRIES):
        try:
            r = requests.get(url, headers=HEADERS, params=params, timeout=15)
        except requests.RequestException:
            time.sleep(delay)
            delay = min(delay * 2, 30)
            continue
        if r.status_code == 200:
            return r.json().get("referenced_works") or []
        if r.status_code in (429, 500, 502, 503, 504):
            wait = float(r.headers.get("Retry-After", delay))
            time.sleep(min(wait, 30))
            delay = min(delay * 2, 30)
            continue
        return []   # non-retryable (e.g. 404)
    return []


def main():
    df = pd.read_csv(INPUT).fillna("")
    has_id = df[df["openalex_id"].str.startswith("https://openalex.org/")]
    print(f"Fetching references for {len(has_id)} papers…")

    # Resume support: skip already-fetched IDs
    done = {}
    try:
        existing = pd.read_csv(OUTPUT)
        done = dict(zip(existing["openalex_id"], existing["references"].fillna("")))
        print(f"  Resuming — {len(done)} already fetched")
    except FileNotFoundError:
        pass

    def flush(rows):
        """Atomically write progress so an interrupted run can resume."""
        tmp = OUTPUT + ".tmp"
        pd.DataFrame(rows).to_csv(tmp, index=False)
        os.replace(tmp, OUTPUT)

    rows = []
    fetched = 0
    for _, row in tqdm(has_id.iterrows(), total=len(has_id)):
        oid = row["openalex_id"]
        if oid in done:
            rows.append({"openalex_id": oid, "references": done[oid]})
            continue
        refs = fetch_references(oid)
        rows.append({"openalex_id": oid, "references": "|".join(refs)})
        fetched += 1
        if fetched % 25 == 0:          # periodic checkpoint for resume safety
            flush(rows)
        time.sleep(DELAY)

    flush(rows)
    out = pd.DataFrame(rows)
    n_with_refs = (out["references"].str.len() > 0).sum()
    total_refs  = out["references"].str.count(r"\|").add(1).where(out["references"] != "", 0).sum()
    print(f"\nWritten {OUTPUT}")
    print(f"  {n_with_refs} papers have references, {int(total_refs)} total reference links")


if __name__ == "__main__":
    main()
