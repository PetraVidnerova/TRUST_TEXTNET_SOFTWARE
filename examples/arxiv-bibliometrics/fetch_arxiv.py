r"""
The one-off helper that produced this example's `export.csv`.

It is not part of the quickstart, which never touches the network: the CSV it
wrote is committed beside it.  It is kept to document how the example was
made.  The committed file was harvested on 2026-09-28 with the defaults below
(`--set cs:cs:DL --from 2023-01-01 --until 2024-12-31 --match '\bcitation'
--limit 200`): 886 records, 224 matching, 200 kept.  OAI-PMH's `from`/`until`
filter on each record's last-modified datestamp, which moves whenever a paper
is revised, so a rerun may select different papers.

What it does: harvests arXiv's Digital Libraries category (`cs.DL`) over a
date window through arXiv's OAI-PMH interface, keeps the records whose title or
abstract mentions citations, takes an evenly spaced, deterministic subset of
them, and writes it in the shape of a Zotero CSV export — one row per paper,
the arXiv identifier in the `Key` column.  arXiv's metadata (titles, authors,
abstracts) is dedicated to the public domain under CC0.

    uv run python3 examples/arxiv-bibliometrics/fetch_arxiv.py
    uv run python3 examples/arxiv-bibliometrics/fetch_arxiv.py --limit 250 --out /tmp/export.csv

Records whose metadata contains an e-mail address are left out, so the
committed file carries no personal contact data.  The harvest is polite: one
request at a time, a pause between pages, and a server's `Retry-After`
honoured.  Standard library only.
"""
import argparse
import csv
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

OAI_URL = "https://oaipmh.arxiv.org/oai"
OAI = "{http://www.openarchives.org/OAI/2.0/}"
ARX = "{http://arxiv.org/OAI/arXiv/}"

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "export.csv"

# The columns of a Zotero CSV export this example fills; the rest of Zotero's
# columns would be blank for an arXiv record and are left out.
COLUMNS = ["Key", "Item Type", "Publication Year", "Author", "Title",
           "Publication Title", "DOI", "Url", "Abstract Note", "Date",
           "Pages", "Issue", "Volume", "Extra"]

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def fetch(params: dict, *, delay: float, retries: int = 5) -> bytes:
    url = f"{OAI_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            # arXiv's front end answers 406 to a request with no Accept header,
            # which is what urllib sends by default.
            request = urllib.request.Request(url, headers={"Accept": "*/*"})
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            # 503 is OAI-PMH flow control and 429 a rate limit; arXiv's front
            # end also answers a transient 406 to a burst of requests.
            if exc.code not in (406, 429, 503) or attempt == retries - 1:
                raise
            wait = int(exc.headers.get("Retry-After") or delay * 4 * (attempt + 1))
            print(f"  server busy, retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def harvest(oai_set: str, start: str, end: str, *, delay: float):
    """Every record in the set whose datestamp falls in [start, end]."""
    params = {"verb": "ListRecords", "metadataPrefix": "arXiv",
              "set": oai_set, "from": start, "until": end}
    page = 0
    while True:
        page += 1
        root = ET.fromstring(fetch(params, delay=delay))
        error = root.find(f"{OAI}error")
        if error is not None:
            if error.get("code") == "noRecordsMatch":
                return
            raise RuntimeError(f"OAI-PMH error {error.get('code')}: {error.text}")
        records = root.findall(f"{OAI}ListRecords/{OAI}record")
        print(f"  page {page}: {len(records)} records", file=sys.stderr)
        for record in records:
            meta = record.find(f"{OAI}metadata/{ARX}arXiv")
            if meta is not None:
                yield meta
        token = root.find(f"{OAI}ListRecords/{OAI}resumptionToken")
        if token is None or not (token.text or "").strip():
            return
        params = {"verb": "ListRecords", "resumptionToken": token.text.strip()}
        time.sleep(delay)


def text(meta, tag: str) -> str:
    node = meta.find(f"{ARX}{tag}")
    return " ".join((node.text or "").split()) if node is not None else ""


def authors(meta) -> str:
    """Zotero's `Last, First; Last, First`."""
    names = []
    for author in meta.findall(f"{ARX}authors/{ARX}author"):
        last = text(author, "keyname")
        first = text(author, "forenames")
        suffix = text(author, "suffix")
        name = f"{last}, {first}" if first else last
        names.append(f"{name}, {suffix}" if suffix else name)
    return "; ".join(names)


def to_row(meta) -> dict | None:
    arxiv_id = text(meta, "id")
    # New-style identifiers only (YYMM.NNNNN): they carry the submission year
    # and are safe as a page filename as they stand.
    match = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}", arxiv_id)
    if not match:
        return None
    journal_ref = text(meta, "journal-ref")
    return {
        "Key": arxiv_id,
        "Item Type": "preprint",
        "Publication Year": str(2000 + int(match.group(1))),
        "Author": authors(meta),
        "Title": text(meta, "title"),
        "Publication Title": journal_ref or "arXiv",
        "DOI": text(meta, "doi").split()[0] if text(meta, "doi") else "",
        "Url": f"https://arxiv.org/abs/{arxiv_id}",
        "Abstract Note": text(meta, "abstract"),
        "Date": f"20{match.group(1)}-{match.group(2)}",
        "Pages": "",
        "Issue": "",
        "Volume": "",
        "Extra": f"arXiv: {arxiv_id} [{text(meta, 'categories')}]",
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[2],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", default="cs:cs:DL",
                        help="OAI-PMH set to harvest (default: cs:cs:DL)")
    parser.add_argument("--from", dest="start", default="2023-01-01",
                        help="first datestamp, YYYY-MM-DD (default: 2023-01-01)")
    parser.add_argument("--until", dest="end", default="2024-12-31",
                        help="last datestamp, YYYY-MM-DD (default: 2024-12-31)")
    parser.add_argument("--match", default=r"\bcitation",
                        help="case-insensitive regex a title or abstract must "
                             r"match (default: '\bcitation')")
    parser.add_argument("--limit", type=int, default=200,
                        help="papers to keep, evenly spaced over the matches "
                             "in identifier order (default: 200)")
    parser.add_argument("--delay", type=float, default=5.0,
                        help="seconds between page requests (default: 5)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help=f"CSV to write (default: {DEFAULT_OUT.name} beside this script)")
    args = parser.parse_args(argv)

    pattern = re.compile(args.match, re.I)
    rows: dict[str, dict] = {}
    for meta in harvest(args.set, args.start, args.end, delay=args.delay):
        row = to_row(meta)
        if row is None or not row["Abstract Note"]:
            continue
        if not pattern.search(f"{row['Title']} {row['Abstract Note']}"):
            continue
        if any(EMAIL.search(value) for value in row.values()):
            continue
        rows[row["Key"]] = row

    ordered = [rows[key] for key in sorted(rows)]
    if len(ordered) > args.limit:
        step = len(ordered) / args.limit
        ordered = [ordered[int(i * step)] for i in range(args.limit)]
    if not ordered:
        sys.exit("fetch_arxiv.py: nothing matched; widen --from/--until or --match")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fout:
        writer = csv.DictWriter(fout, fieldnames=COLUMNS, quoting=csv.QUOTE_ALL,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(ordered)
    print(f"{len(rows)} matching records; wrote {len(ordered)} to {args.out}")


if __name__ == "__main__":
    main()
