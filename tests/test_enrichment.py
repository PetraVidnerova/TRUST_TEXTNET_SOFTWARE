"""
Tests for the enrichment, coupling and fine-tuning stages.

Covers the I/O and edge-case matrix of story 7 on small synthetic corpora.  No
test touches the network: ``requests.get`` is replaced by a fake OpenAlex that
answers from tables the test sets up, and the network stages run in-process
so the fake is the only thing they can reach.  No test loads a model — the
fine-tuning refusals all happen before one would load, and the tokenizer and
model loaders are rigged to fail the test if they are reached.

Run with:
    uv run python3 -m pytest test_enrichment.py
"""
import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import requests
import scipy.sparse as sp

from corpus_network import alignment
from corpus_network import openalex_client
from test_alignment import load_script, set_config
from test_identity import (CONFIG, REPO_ROOT, derived, make_corpus, read_csv,
                           run, write_csv)

ID = "paper_id"
CONTACT = "tester@example.org"
OPENALEX = """
    [openalex]
    contact = "tester@example.org"
    request_delay = 0
    max_retries = 2
    """
ENRICH_CONFIG = CONFIG + OPENALEX
OA = "https://openalex.org/"
W = OA + "W"


# ── A fake OpenAlex ──────────────────────────────────────────────────────────

class FakeResponse:
    def __init__(self, status_code: int, payload=None, headers=None):
        self.status_code = status_code
        self.payload = payload or {}
        self.headers = headers or {}

    def json(self):
        return self.payload


class FakeOpenAlex:
    """Answers DOI lookups, title searches and reference fetches from tables.

    ``down`` holds DOIs or work ids whose requests raise a connection error;
    ``stop_after`` raises KeyboardInterrupt on that many-plus-one-th request,
    which is how a test kills a run midway.  ``scripted[doi]`` is a queue of
    responses served, one per request, before the tables are consulted;
    ``always[doi]`` answers every request for that DOI.
    """

    def __init__(self):
        self.dois: dict[str, str] = {}
        self.titles: dict[str, list[dict]] = {}
        self.refs: dict[str, list[str]] = {}
        self.down: set[str] = set()
        self.calls: list[str] = []
        self.stop_after: int | None = None
        self.scripted: dict[str, list[FakeResponse]] = {}
        self.always: dict[str, FakeResponse] = {}

    def __call__(self, url, headers=None, params=None, timeout=None):
        if self.stop_after is not None and len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt
        self.calls.append(url)
        assert (params or {}).get("mailto") == CONTACT
        if "/works/https://doi.org/" in url:
            doi = url.split("https://doi.org/", 1)[1]
            if doi in self.down:
                raise requests.ConnectionError("down")
            if self.scripted.get(doi):
                return self.scripted[doi].pop(0)
            if doi in self.always:
                return self.always[doi]
            if doi in self.dois:
                return FakeResponse(200, {"id": self.dois[doi]})
            return FakeResponse(404)
        if url.endswith("/works"):
            title = params["filter"].split(":", 1)[1]
            return FakeResponse(200, {"results": self.titles.get(title, [])})
        work = url.rsplit("/", 1)[1]
        if work in self.down:
            raise requests.ConnectionError("down")
        if OA + work in self.refs:
            return FakeResponse(200, {"id": OA + work,
                                      "referenced_works": self.refs[OA + work]})
        return FakeResponse(404)

    def doi_calls(self) -> list[str]:
        return [u.split("https://doi.org/", 1)[1] for u in self.calls
                if "/works/https://doi.org/" in u]

    def work_calls(self) -> list[str]:
        return [OA + u.rsplit("/", 1)[1] for u in self.calls
                if "/works/W" in u]


@pytest.fixture
def openalex(monkeypatch):
    fake = FakeOpenAlex()
    monkeypatch.setattr(requests, "get", fake)
    monkeypatch.setattr(openalex_client, "sleep", lambda _s: None)
    return fake


# ── Corpora ──────────────────────────────────────────────────────────────────

def source_rows(n: int) -> list[dict]:
    return [{
        "Key": f"P{i:03d}",
        "Author": f"Surname{i}, A.",
        "Publication Year": str(2000 + i % 20),
        "Title": f"paper number {i}",
        "Publication Title": "Journal",
        "Volume": "1", "Issue": "1", "Pages": "1-2",
        "DOI": f"10.5555/p.{i}",
        "Url": "",
        "Abstract Note": f"abstract of paper {i} about topic {i % 3}",
    } for i in range(n)]


def ingest(root: Path, rows: list[dict], config: str = ENRICH_CONFIG) -> Path:
    make_corpus(root, rows, config=config, annotations=False)
    run("csv2csv.py", cwd=root)
    return root


def work_of(paper_id: str) -> str:
    return f"{W}{paper_id}"


def know_every_doi(fake: FakeOpenAlex, root: Path) -> None:
    for row in read_csv(derived(root, "Mini.csv")):
        fake.dois[row["doi"]] = work_of(row[ID])


def find_ids(root: Path, monkeypatch, *argv):
    module = load_script("find_openalex_ids.py", root, monkeypatch, *argv)
    module.main()
    return module


def fetch_refs(root: Path, monkeypatch, *argv):
    module = load_script("fetch_references.py", root, monkeypatch, *argv)
    module.main()
    return module


def enriched(root: Path) -> list[dict]:
    return read_csv(derived(root, "Mini_openalex.csv"))


def outcome(root: Path) -> dict[str, tuple[str, str]]:
    return {r[ID]: (r["openalex_id"], r["match_method"]) for r in enriched(root)}


# ── find_openalex_ids.py ─────────────────────────────────────────────────────

def test_lookup_refuses_without_a_contact(tmp_path, monkeypatch, openalex):
    root = ingest(tmp_path / "c", source_rows(3), config=CONFIG)
    with pytest.raises(SystemExit) as exc:
        find_ids(root, monkeypatch)
    assert exc.value.code != 0
    assert openalex.calls == []


def test_no_match_is_recorded_unmatched_and_not_requeried(tmp_path, monkeypatch,
                                                          openalex, capsys):
    root = ingest(tmp_path / "c", source_rows(4))
    know_every_doi(openalex, root)
    del openalex.dois["10.5555/p.2"]
    find_ids(root, monkeypatch)

    result = outcome(root)
    assert len(result) == 4                       # the row is kept
    assert result["P002"] == ("", "unmatched")
    assert result["P000"] == (work_of("P000"), "doi")
    assert "unmatched (OpenAlex has no candidate): 1" in capsys.readouterr().out

    openalex.calls.clear()
    find_ids(root, monkeypatch)
    assert openalex.calls == []                   # settled: not asked again

    openalex.dois["10.5555/p.2"] = work_of("P002")
    find_ids(root, monkeypatch, "--retry-unmatched")
    assert openalex.doi_calls() == ["10.5555/p.2"]
    assert outcome(root)["P002"] == (work_of("P002"), "doi")


def test_a_failed_lookup_is_recorded_and_retried(tmp_path, monkeypatch, openalex,
                                                 capsys):
    root = ingest(tmp_path / "c", source_rows(4))
    know_every_doi(openalex, root)
    openalex.down.add("10.5555/p.1")
    find_ids(root, monkeypatch)

    assert outcome(root)["P001"] == ("", "failed")
    assert "failed (OpenAlex could not be asked): 1" in capsys.readouterr().out
    # retries exhausted: max_retries attempts at the DOI, then the title search
    assert openalex.doi_calls().count("10.5555/p.1") == 2

    openalex.down.clear()
    openalex.calls.clear()
    find_ids(root, monkeypatch)                   # no flag needed for failures
    assert openalex.doi_calls() == ["10.5555/p.1"]
    assert outcome(root)["P001"] == (work_of("P001"), "doi")


def test_title_search_match_records_its_method(tmp_path, monkeypatch, openalex):
    rows = source_rows(2)
    rows[1]["DOI"] = ""
    root = ingest(tmp_path / "c", rows)
    know_every_doi(openalex, root)
    openalex.titles["paper number 1"] = [{
        "id": work_of("P001"), "display_name": "Paper number 1",
        "publication_year": 2001,
        "authorships": [{"author": {"display_name": "A. Surname1"}}]}]
    find_ids(root, monkeypatch)
    assert outcome(root)["P001"] == (work_of("P001"), "title+year+author")


def test_a_rejected_request_is_failed_not_unmatched(tmp_path, monkeypatch,
                                                    openalex):
    root = ingest(tmp_path / "c", source_rows(3))
    know_every_doi(openalex, root)
    openalex.always["10.5555/p.1"] = FakeResponse(403)
    find_ids(root, monkeypatch)
    assert outcome(root)["P001"] == ("", "failed")


def test_a_rejected_title_search_is_failed(tmp_path, monkeypatch, openalex):
    rows = source_rows(2)
    rows[1]["DOI"] = ""
    root = ingest(tmp_path / "c", rows)
    know_every_doi(openalex, root)
    real = requests.get

    def search_forbidden(url, **kwargs):
        if url.endswith("/works"):
            openalex.calls.append(url)
            return FakeResponse(403)
        return real(url, **kwargs)
    monkeypatch.setattr(requests, "get", search_forbidden)
    find_ids(root, monkeypatch)
    assert outcome(root)["P001"] == ("", "failed")


@pytest.mark.parametrize("retry_after", ["0", "soon"])
def test_rate_limit_is_retried(tmp_path, monkeypatch, openalex, retry_after):
    root = ingest(tmp_path / "c", source_rows(2))
    know_every_doi(openalex, root)
    openalex.scripted["10.5555/p.1"] = [
        FakeResponse(429, headers={"Retry-After": retry_after})]
    find_ids(root, monkeypatch)
    assert openalex.doi_calls().count("10.5555/p.1") == 2
    assert outcome(root)["P001"] == (work_of("P001"), "doi")


def test_persistent_rate_limit_is_failed(tmp_path, monkeypatch, openalex):
    root = ingest(tmp_path / "c", source_rows(2))
    know_every_doi(openalex, root)
    openalex.always["10.5555/p.1"] = FakeResponse(429)
    find_ids(root, monkeypatch)
    assert openalex.doi_calls().count("10.5555/p.1") == 2    # max_retries
    assert outcome(root)["P001"] == ("", "failed")


def test_a_changed_doi_is_requeried(tmp_path, monkeypatch, openalex):
    rows = source_rows(4)
    root = ingest(tmp_path / "c", rows)
    know_every_doi(openalex, root)
    find_ids(root, monkeypatch)

    rows = [dict(r) for r in rows]
    rows[2]["DOI"] = "10.5555/renamed"
    ingest(root, rows)
    openalex.dois["10.5555/renamed"] = W + "new"
    openalex.calls.clear()
    find_ids(root, monkeypatch)
    assert openalex.calls and openalex.doi_calls() == ["10.5555/renamed"]
    assert outcome(root)["P002"] == (W + "new", "doi")
    assert outcome(root)["P001"] == (work_of("P001"), "doi")


def test_a_changed_title_is_requeried(tmp_path, monkeypatch, openalex):
    rows = source_rows(2)
    rows[1]["DOI"] = ""
    root = ingest(tmp_path / "c", rows)
    know_every_doi(openalex, root)
    openalex.titles["paper number 1"] = [{
        "id": W + "old", "display_name": "paper number 1",
        "publication_year": 2001, "authorships": []}]
    find_ids(root, monkeypatch)
    assert outcome(root)["P001"] == (W + "old", "title+year")

    rows = [dict(r) for r in rows]
    rows[1]["Title"] = "paper number one"
    ingest(root, rows)
    openalex.titles["paper number one"] = [{
        "id": W + "fixed", "display_name": "paper number one",
        "publication_year": 2001, "authorships": []}]
    openalex.calls.clear()
    find_ids(root, monkeypatch)
    assert len(openalex.calls) == 1 and openalex.calls[0].endswith("/works")
    assert outcome(root)["P001"] == (W + "fixed", "title+year")


def test_interrupted_lookup_keeps_a_checkpoint_and_resumes(tmp_path, monkeypatch,
                                                          openalex):
    root = ingest(tmp_path / "c", source_rows(100))
    know_every_doi(openalex, root)
    openalex.stop_after = 60
    with pytest.raises(KeyboardInterrupt):
        find_ids(root, monkeypatch)

    table = enriched(root)
    assert len(table) == 100                      # always the whole corpus
    settled = [r[ID] for r in table if r["openalex_id"]]
    assert len(settled) >= 50
    assert all(r["match_method"] == "" for r in table if not r["openalex_id"])

    openalex.stop_after = None
    openalex.calls.clear()
    find_ids(root, monkeypatch)
    by_doi = {r["doi"]: r[ID] for r in table}
    requeried = {by_doi[d] for d in openalex.doi_calls()}
    assert requeried == {r[ID] for r in table} - set(settled)
    assert all(o == (work_of(pid), "doi") for pid, o in outcome(root).items())


def test_reordered_corpus_reuses_every_settled_row(tmp_path, monkeypatch, openalex):
    rows = source_rows(12)
    root = ingest(tmp_path / "c", rows)
    know_every_doi(openalex, root)
    find_ids(root, monkeypatch)
    before = outcome(root)

    shuffled = rows[:]
    random.Random(3).shuffle(shuffled)
    ingest(root, shuffled)                        # same corpus, new row order
    openalex.calls.clear()
    find_ids(root, monkeypatch)

    assert openalex.calls == []
    assert outcome(root) == before
    assert [r[ID] for r in enriched(root)] == \
        [r[ID] for r in read_csv(derived(root, "Mini.csv"))]


def test_legacy_rows_without_an_outcome_are_requeried(tmp_path, monkeypatch,
                                                     openalex):
    root = ingest(tmp_path / "c", source_rows(3))
    know_every_doi(openalex, root)
    legacy = read_csv(derived(root, "Mini.csv"))
    for i, row in enumerate(legacy):
        row["openalex_id"] = work_of(row[ID]) if i else ""
        row["match_method"] = "recovered" if i else ""
    write_csv(derived(root, "Mini_openalex.csv"), legacy)

    find_ids(root, monkeypatch)
    assert openalex.doi_calls() == ["10.5555/p.0"]
    assert outcome(root)["P001"] == (work_of("P001"), "recovered")


# ── fetch_references.py ──────────────────────────────────────────────────────

def enrich_by_hand(root: Path, ids: dict[str, str]) -> None:
    """The enriched table find_openalex_ids.py would write, ids chosen here."""
    table = read_csv(derived(root, "Mini.csv"))
    for row in table:
        row["openalex_id"] = ids.get(row[ID], "")
        row["match_method"] = "doi" if row["openalex_id"] else "unmatched"
    write_csv(derived(root, "Mini_openalex.csv"), table)


def references(root: Path) -> dict[str, dict]:
    return {r["openalex_id"]: r for r in read_csv(derived(root, "Mini_references.csv"))}


@pytest.fixture
def refs_corpus(tmp_path):
    """Five papers: P000/P001 share one id, P004 has none."""
    root = ingest(tmp_path / "c", source_rows(5))
    enrich_by_hand(root, {"P000": W + "1", "P001": W + "1", "P002": W + "2",
                          "P003": W + "3"})
    return root


def test_fetch_reads_the_corpus_table_not_the_cluster_table(refs_corpus,
                                                           monkeypatch, openalex):
    assert not derived(refs_corpus, "Mini_clusters.csv").exists()
    openalex.refs = {W + "1": [], W + "2": [], W + "3": []}
    fetch_refs(refs_corpus, monkeypatch)
    assert set(references(refs_corpus)) == {W + "1", W + "2", W + "3"}


def test_fetch_records_ok_not_found_and_failed(refs_corpus, monkeypatch, openalex,
                                               capsys):
    openalex.refs = {W + "1": [W + "90", W + "91"]}      # W2 unknown → 404
    openalex.down.add("W3")
    fetch_refs(refs_corpus, monkeypatch)

    refs = references(refs_corpus)
    assert refs[W + "1"]["status"] == "ok"
    assert refs[W + "1"]["references"] == f"{W}90|{W}91"
    assert refs[W + "2"]["status"] == "not_found"
    assert refs[W + "3"]["status"] == "failed"
    out = capsys.readouterr().out
    assert "not_found: 1" in out and "failed: 1" in out
    # the shared id is one row and one request
    assert openalex.work_calls().count(W + "1") == 1
    assert len(read_csv(derived(refs_corpus, "Mini_references.csv"))) == 3

    openalex.down.clear()
    openalex.refs[W + "3"] = [W + "90"]
    openalex.calls.clear()
    fetch_refs(refs_corpus, monkeypatch)
    assert openalex.work_calls() == [W + "3"]            # only the failure
    assert references(refs_corpus)[W + "3"]["status"] == "ok"


def test_legacy_empty_reference_rows_are_refetched(refs_corpus, monkeypatch,
                                                  openalex):
    write_csv(derived(refs_corpus, "Mini_references.csv"), [
        {"openalex_id": W + "1", "references": W + "90"},
        {"openalex_id": W + "2", "references": ""},
    ], fieldnames=["openalex_id", "references"])
    openalex.refs = {W + "2": [], W + "3": [W + "90"]}
    fetch_refs(refs_corpus, monkeypatch)

    assert sorted(openalex.work_calls()) == [W + "2", W + "3"]
    refs = references(refs_corpus)
    assert refs[W + "1"] == {"openalex_id": W + "1", "references": W + "90",
                             "status": "ok"}
    assert refs[W + "2"]["status"] == "ok"


def test_interrupted_fetch_checkpoints_and_resumes(tmp_path, monkeypatch, openalex):
    root = ingest(tmp_path / "c", source_rows(60))
    enrich_by_hand(root, {f"P{i:03d}": f"{W}{i + 1}" for i in range(60)})
    openalex.refs = {f"{W}{i + 1}": [] for i in range(60)}
    openalex.stop_after = 30
    with pytest.raises(KeyboardInterrupt):
        fetch_refs(root, monkeypatch)
    saved = references(root)
    assert len(saved) >= 25
    assert all(r["status"] == "ok" for r in saved.values())

    openalex.stop_after = None
    openalex.calls.clear()
    fetch_refs(root, monkeypatch)
    assert set(openalex.work_calls()) == {f"{W}{i + 1}" for i in range(60)} - set(saved)
    assert len(references(root)) == 60


# ── compute_coupling.py ──────────────────────────────────────────────────────

def test_shared_id_couples_every_paper_holding_it(refs_corpus):
    write_csv(derived(refs_corpus, "Mini_references.csv"), [
        {"openalex_id": W + "1", "references": f"{W}90|{W}91|{W}92", "status": "ok"},
        {"openalex_id": W + "2", "references": f"{W}90", "status": "ok"},
        {"openalex_id": W + "3", "references": "", "status": "failed"},
    ])
    result = run("compute_coupling.py", cwd=refs_corpus)

    out = result.stdout
    assert "1 OpenAlex id(s) shared by 2 papers" in out
    assert f"{W}1: P000, P001" in out
    assert "without: 1" in out
    assert "WARNING: 1 OpenAlex id(s) (1 papers) have references whose fetch failed" in out

    mat = sp.load_npz(derived(refs_corpus, "Mini_coupling.npz")).toarray()
    ids = [r[ID] for r in enriched(refs_corpus)]
    i0, i1, i2 = ids.index("P000"), ids.index("P001"), ids.index("P002")
    assert mat[i0, i1] == 3                       # full reference count
    assert mat[i0, i2] == 1 and mat[i1, i2] == 1  # both rows coupled
    guard = run("verify_alignment.py", cwd=refs_corpus)
    assert "aligned  coupling_npz" in guard.stdout


def test_unfinished_lookup_is_warned_about(tmp_path, monkeypatch, openalex,
                                          capsys):
    root = ingest(tmp_path / "c", source_rows(30))
    know_every_doi(openalex, root)
    openalex.stop_after = 27
    with pytest.raises(KeyboardInterrupt):
        find_ids(root, monkeypatch)
    pending = sum(1 for r in enriched(root) if not r["openalex_id"])
    assert pending == 5
    openalex.stop_after = None
    openalex.refs = {work_of(f"P{i:03d}"): [W + "90"] for i in range(30)}
    capsys.readouterr()

    fetch_refs(root, monkeypatch)
    warning = (f"WARNING: {pending} paper(s) have an unfinished (blank) or "
               "'failed' OpenAlex lookup")
    assert warning in capsys.readouterr().out
    assert warning in run("compute_coupling.py", cwd=root).stdout


def test_coupling_warns_about_legacy_and_missing_references(refs_corpus):
    write_csv(derived(refs_corpus, "Mini_references.csv"), [
        {"openalex_id": W + "1", "references": W + "90"},
        {"openalex_id": W + "2", "references": ""},
    ], fieldnames=["openalex_id", "references"])          # W3 has no row
    out = run("compute_coupling.py", cwd=refs_corpus).stdout
    assert ("WARNING: 1 OpenAlex id(s) (1 papers) have an empty reference list "
            "with no recorded status") in out
    assert "WARNING: 1 OpenAlex id(s) (1 papers) have no reference row at all" in out
    assert "fetch failed" not in out
    assert out.count("WARNING") == 2          # the non-empty legacy row is fine


def test_checkpoint_keeps_legacy_rows_still_queued(tmp_path, monkeypatch, openalex):
    root = ingest(tmp_path / "c", source_rows(30))
    enrich_by_hand(root, {f"P{i:03d}": f"{W}{i + 1}" for i in range(30)})
    write_csv(derived(root, "Mini_references.csv"),
              [{"openalex_id": f"{W}{i + 1}", "references": ""} for i in range(30)],
              fieldnames=["openalex_id", "references"])
    openalex.refs = {f"{W}{i + 1}": [] for i in range(30)}
    openalex.stop_after = 26
    with pytest.raises(KeyboardInterrupt):
        fetch_refs(root, monkeypatch)
    saved = references(root)
    assert len(saved) == 30                       # nothing queued was dropped
    assert sum(r["status"] == "ok" for r in saved.values()) == 25


# ── finetune_specter2.py ─────────────────────────────────────────────────────

class ModelLoaded(Exception):
    pass


def no_models(module, monkeypatch):
    """Make reaching any model or tokenizer load a test failure."""
    def refuse(*_a, **_k):
        raise ModelLoaded("a model was loaded before the pre-flight refused")
    monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", refuse)
    monkeypatch.setattr(module.AutoAdapterModel, "from_pretrained", refuse)


def coupled_corpus(root: Path, rows: list[dict]) -> Path:
    """Ingest, enrich and couple: papers in the same topic share a reference."""
    ingest(root, rows)
    table = read_csv(derived(root, "Mini.csv"))
    enrich_by_hand(root, {r[ID]: work_of(r[ID]) for r in table})
    write_csv(derived(root, "Mini_references.csv"), [
        {"openalex_id": work_of(r[ID]),
         "references": f"{W}topic{int(r[ID][1:]) % 3}|{W}topicB{int(r[ID][1:]) % 3}",
         "status": "ok"} for r in table])
    run("compute_coupling.py", cwd=root)
    return root


def finetune(root: Path, monkeypatch, *argv):
    module = load_script("finetune_specter2.py", root, monkeypatch, *argv)
    no_models(module, monkeypatch)
    return module


def test_build_texts_follows_the_coupling_record_on_a_shuffled_corpus(
        tmp_path, monkeypatch):
    rows = source_rows(9)
    random.Random(11).shuffle(rows)
    root = coupled_corpus(tmp_path / "c", rows)
    module = finetune(root, monkeypatch)

    plan = module.preflight(module.CFG, 2)
    record = json.loads(derived(root, "Mini_coupling.record.json").read_text())
    assert plan.paper_ids == record["paper_ids"]
    assert plan.paper_ids != sorted(plan.paper_ids)     # really shuffled
    texts = module.build_texts(plan.rows, plan.paper_ids, "[SEP]")
    by_id = {r["Key"]: r for r in rows}
    for pid, text in zip(record["paper_ids"], texts):
        assert text == by_id[pid]["Title"] + "[SEP]" + by_id[pid]["Abstract Note"]
    # every pair couples papers of one topic, as the references say
    for i, j in plan.pairs:
        assert int(plan.paper_ids[i][1:]) % 3 == int(plan.paper_ids[j][1:]) % 3


def test_finetune_refuses_a_matrix_the_corpus_has_moved_away_from(
        tmp_path, monkeypatch, capsys):
    root = coupled_corpus(tmp_path / "c", source_rows(6))
    for name in ("Mini.csv", "Mini_openalex.csv"):
        table = read_csv(derived(root, name))
        write_csv(derived(root, name), table[::-1])
    module = finetune(root, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code != 0
    err = capsys.readouterr().err
    assert "not aligned" in err and "order differs" in err


def test_finetune_refuses_without_pairs(tmp_path, monkeypatch, capsys):
    root = coupled_corpus(tmp_path / "c", source_rows(6))
    module = finetune(root, monkeypatch, "--min-coupling", "3")
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code != 0
    err = capsys.readouterr().err
    assert "the highest coupling is 2" in err and "min_coupling" in err


def test_finetune_refuses_to_write_into_the_adapter_in_use(tmp_path, monkeypatch,
                                                           capsys):
    root = coupled_corpus(tmp_path / "c", source_rows(6))
    set_config(root, ENRICH_CONFIG + """
    [artifacts]
    adapter_out_dir = "Mini_adapter"
    """)
    module = finetune(root, monkeypatch)
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code != 0
    assert "adapter_out_dir" in capsys.readouterr().err


def test_training_record_names_what_the_adapter_came_from(tmp_path, monkeypatch):
    root = coupled_corpus(tmp_path / "c", source_rows(6))
    module = finetune(root, monkeypatch)
    plan = module.preflight(module.CFG, 2)
    out = tmp_path / "adapter"
    out.mkdir()
    path = module.write_training_record(str(out), plan, {"epochs": 3})
    data = json.loads(Path(path).read_text())
    assert Path(path).name == "training.json"
    assert data["hyperparameters"] == {"epochs": 3}
    assert data["base_model"] == module.BASE_MODEL
    assert data["pairs"] == len(plan.pairs) > 0
    assert data["coupling"]["sha256"] == alignment.file_digest(
        str(derived(root, "Mini_coupling.npz")))


# ── Imports without torch ────────────────────────────────────────────────────

def test_enrichment_stages_import_without_torch(tmp_path):
    code = ("import sys\n"
            "for name in ('torch', 'transformers', 'adapters'):\n"
            "    sys.modules[name] = None\n"
            "from corpus_network import find_openalex_ids, fetch_references, "
            "compute_coupling\n")
    set_config(tmp_path, CONFIG)      # the scripts resolve a configuration at import
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


# ── ARTCON ───────────────────────────────────────────────────────────────────

ARTCON_DIR = REPO_ROOT / "data" / "artcon"
ARTCON_FILES = ("ArtCon.csv", "ArtCon_openalex.csv", "ArtCon_references.csv")
# Copied too when present, so the guard proves the new matrix beside them.
ARTCON_SPACES = ("specter2_embeddings", "specter2finetuned_embeddings",
                 "tfidf_embeddings")


@pytest.mark.skipif(not all((ARTCON_DIR / n).exists() for n in ARTCON_FILES),
                    reason="ARTCON's untracked data artifacts are not present")
def test_artcon_papers_sharing_an_id_are_no_longer_all_zero(tmp_path):
    """On a copy: ARTCON's real files are read, never written."""
    import shutil
    # ARTCON is one configured corpus: its file, not a built-in default, says
    # where its artifacts are.
    shutil.copy(ARTCON_DIR / "artcon.toml", tmp_path / "artcon.toml")
    for name in ARTCON_FILES:
        shutil.copy(ARTCON_DIR / name, tmp_path / name)
    for stem in ARTCON_SPACES:
        for name in (f"{stem}.npy", f"{stem}.record.json"):
            if (ARTCON_DIR / name).exists():
                shutil.copy(ARTCON_DIR / name, tmp_path / name)
    run("compute_coupling.py", "--config", "artcon.toml", cwd=tmp_path)

    rows = read_csv(tmp_path / "ArtCon_openalex.csv")
    refs = {r["openalex_id"]: r["references"]
            for r in read_csv(tmp_path / "ArtCon_references.csv")}
    last = {r["openalex_id"]: i for i, r in enumerate(rows) if r["openalex_id"]}
    previously_zero = [i for i, r in enumerate(rows)
                       if r["openalex_id"] and last[r["openalex_id"]] != i]
    assert previously_zero
    mat = sp.load_npz(tmp_path / "ArtCon_coupling.npz").tocsr()
    for i in previously_zero:
        if refs.get(rows[i]["openalex_id"]):
            assert mat[i].nnz > 0, rows[i][ID]
    result = run("verify_alignment.py", "--config", "artcon.toml", cwd=tmp_path)
    assert "aligned  coupling_npz" in result.stdout
