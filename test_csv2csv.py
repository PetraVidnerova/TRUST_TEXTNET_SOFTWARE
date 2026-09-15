"""
Tests for mapping-driven ingest (`csv2csv.py`).

This is the stage that makes the pipeline source-agnostic: a bibliographic
export from any reference manager or database is ingested by declaring which of
its columns supply the canonical fields. Resolver-level tests cover the mapping
itself; these run the script end to end against a non-Zotero export.  Identity —
which column supplies `paper_id`, and what happens when it is missing or
duplicated — is covered by test_identity.py.

Run with:
    uv run python3 -m pytest test_csv2csv.py
"""
import csv
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import corpus_config

REPO_ROOT = Path(__file__).resolve().parent

# A Scopus-shaped export: none of these column names is the Zotero one.
SOURCE_ROWS = [
    {
        "EID": "2-s2.0-1",
        "Authors": "Smith, J.",
        "Year": "2019",
        "Document Title": "Machine consciousness revisited",
        "Source title": "Journal of Mind",
        "Volume": "12",
        "Issue": "3",
        "Page range": "1-20",
        "DOI": "10.1/aa",
        "Link": "http://a",
        "Abstract": "We revisit machine consciousness.",
    },
    {
        "EID": "2-s2.0-2",
        "Authors": "Lopez, M.",
        "Year": "2021",
        "Document Title": "Attention schema and awareness",
        "Source title": "Cognition Today",
        "Volume": "4",
        "Issue": "1",
        "Page range": "33-50",
        "DOI": "10.1/bb",
        "Link": "http://b",
        "Abstract": "The attention schema theory explains awareness reports.",
    },
]

CONFIG = """
    [corpus]
    name = "MiniScopus"
    output_dir = "derived"

    [source]
    kind = "scopus"
    path = "scopus_export.csv"

    [source.fields]
    key      = "EID"
    authors  = "Authors"
    year     = "Year"
    title    = "Document Title"
    journal  = "Source title"
    volume   = "Volume"
    issue    = "Issue"
    pages    = "Page range"
    doi      = "DOI"
    url      = "Link"
    abstract = "Abstract"
    """


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def corpus(tmp_path):
    """A non-Zotero source export plus a config declaring how to read it."""
    write_csv(tmp_path / "scopus_export.csv", SOURCE_ROWS)
    (tmp_path / "corpus.toml").write_text(textwrap.dedent(CONFIG), encoding="utf-8")
    return tmp_path


def run_ingest(cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "csv2csv.py")],
        cwd=cwd, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    return result


def read_canonical(corpus_dir: Path) -> tuple[list[str], list[dict]]:
    out = corpus_dir / "derived" / "MiniScopus.csv"
    assert out.is_file(), f"{out} was not written"
    with open(out, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames), list(reader)


def test_ingest_writes_the_canonical_schema(corpus):
    run_ingest(corpus)
    header, rows = read_canonical(corpus)
    assert header == corpus_config.CANONICAL_FIELDS
    assert len(rows) == len(SOURCE_ROWS)


def test_ingest_maps_every_declared_column(corpus):
    run_ingest(corpus)
    _, rows = read_canonical(corpus)
    assert rows[0] == {
        "paper_id": "2-s2.0-1",
        "authors": "Smith, J.",
        "year": "2019",
        "title": "Machine consciousness revisited",
        "journal": "Journal of Mind",
        "volume": "12",
        "issue": "3",
        "pages": "1-20",
        "doi": "10.1/aa",
        "url": "http://a",
        "abstract": "We revisit machine consciousness.",
    }


def test_ingest_writes_under_the_configured_output_dir_only(corpus):
    run_ingest(corpus)
    produced = sorted(p.relative_to(corpus).as_posix()
                      for p in corpus.rglob("*") if p.is_file())
    assert produced == ["corpus.toml", "derived/MiniScopus.csv", "scopus_export.csv"]


def test_backfilled_export_wins_over_the_raw_source(corpus):
    """fetch_abstracts.py writes <source stem>_abstracts.csv; when that exists it
    is the export to ingest, since it is the one carrying the filled abstracts."""
    backfilled = [dict(row) for row in SOURCE_ROWS]
    backfilled[0]["Abstract"] = "Abstract recovered from OpenAlex."
    derived = corpus / "derived"
    derived.mkdir()
    write_csv(derived / "scopus_export_abstracts.csv", backfilled)

    run_ingest(corpus)
    _, rows = read_canonical(corpus)
    assert rows[0]["abstract"] == "Abstract recovered from OpenAlex."


def test_raw_source_is_used_when_no_backfilled_export_exists(corpus):
    run_ingest(corpus)
    _, rows = read_canonical(corpus)
    assert rows[0]["abstract"] == "We revisit machine consciousness."


def test_missing_source_refuses_without_writing(corpus):
    (corpus / "scopus_export.csv").unlink()
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "csv2csv.py")],
        cwd=corpus, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "scopus_export.csv" in result.stderr
    assert not (corpus / "derived").exists()
