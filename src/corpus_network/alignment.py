"""
Alignment guard for the representation arrays and the coupling matrix.

Every embedding array and the coupling matrix is addressed by row: row *i* of
each must be the same paper, the paper at position *i* of the canonical corpus.
Nothing in an ``.npy`` or ``.npz`` says which papers it holds, so a stale or
truncated array would otherwise misattribute papers without a sound.

Two halves live here:

* :func:`write_build_record` — called by every array writer in the same run as
  the array.  The record lists the ``paper_id`` sequence the array was built
  from, its row count and a digest of the file, so a record cannot vouch for
  an array written by some other run.
* :func:`verify` — proves every enabled space's array, and the coupling
  matrix, against the canonical corpus.  It is strict: an array with no build
  record is refused, never trusted, and so is a record missing its format,
  artifact or digest.  It reports every divergence it finds, each naming the
  artifact, its configuration key and either both row counts or the first
  differing row and ``paper_id``.

The canonical corpus is the table :func:`paper_identity.corpus_rows` returns —
the one the writers embed.  When both the OpenAlex-enriched table and the
canonical table exist, their ``paper_id`` sequences must agree too: otherwise
the writers and the guard could both follow a stale enriched table and agree
with each other while the corpus has moved on.

An enabled space whose array does not exist is reported as "not built", which
is not a divergence.  ``verify_alignment.py`` is the command-line face of this
module; ``rebuild_spaces.py`` rebuilds the arrays and then runs it.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from corpus_network import corpus_config
from corpus_network import paper_identity

RECORD_FORMAT = 1
REBUILD_SCRIPT = "rebuild_spaces.py"
IDS_KEY = paper_identity.ID_COLUMN + "s"

# Space → (array artifact key, build-record artifact key).
SPACE_ARTIFACTS: dict[str, tuple[str, str]] = {
    "semantic": ("semantic_embeddings", "semantic_record"),
    "finetuned": ("finetuned_embeddings", "finetuned_record"),
    "lexical": ("lexical_embeddings", "lexical_record"),
}
# The coupling matrix is guarded exactly like a space, but is not selectable.
COUPLING_ARTIFACT = ("coupling_npz", "coupling_record")

RECORD_KEYS = {array_key: record_key for array_key, record_key
               in [*SPACE_ARTIFACTS.values(), COUPLING_ARTIFACT]}

ALIGNED = "aligned"
NOT_BUILT = "not built"
UNRECORDED = "no build record"
DIVERGED = "diverged"


# ── Build records ────────────────────────────────────────────────────────────

def record_path(cfg, array_key: str) -> str:
    if array_key not in RECORD_KEYS:
        raise KeyError(f"'{array_key}' is not a guarded array")
    return cfg.artifact(RECORD_KEYS[array_key])


def file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discard_build_record(cfg, array_key: str) -> None:
    """Remove an array's build record before the array is rewritten.

    Called just before the writer saves, so a run that dies between the array
    and its record leaves an unrecorded array — which the guard refuses — rather
    than a new array beside an old record.
    """
    path = record_path(cfg, array_key)
    if os.path.exists(path):
        os.remove(path)


def write_build_record(cfg, array_key: str, paper_ids, *, source: str) -> str:
    """Record the ``paper_id`` sequence ``array_key`` was just built from.

    Must be called in the same run that wrote the array, after it was saved:
    the record carries the array's digest and row count as they are on disk.
    Written atomically, so a reader never sees half a record.
    """
    array = cfg.artifact(array_key)
    ids = [str(pid or "").strip() for pid in paper_ids]
    payload = {
        "format": RECORD_FORMAT,
        "artifact": array_key,
        "array": array,
        "rows": array_rows(array, array_key),
        "sha256": file_digest(array),
        "source_table": source,
        "built_by": os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        IDS_KEY: ids,
    }
    target = record_path(cfg, array_key)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    os.replace(tmp, target)
    return target


def read_build_record(path: str) -> dict:
    """Read a build record, refusing one that cannot vouch for an array.

    ``format``, ``artifact`` and ``sha256`` are required, not optional: a
    partial or hand-written record without a digest would otherwise vouch for
    any array that happens to have the right number of rows.
    """
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    if not isinstance(record, dict):
        raise ValueError("top level is not an object")
    if "format" not in record:
        raise ValueError("no 'format'")
    if record["format"] != RECORD_FORMAT:
        raise ValueError(f"unsupported format {record['format']!r} "
                         f"(expected {RECORD_FORMAT})")
    if not isinstance(record.get("artifact"), str) or not record["artifact"]:
        raise ValueError("no 'artifact'")
    sha = record.get("sha256")
    if not isinstance(sha, str) or len(sha) != 64:
        raise ValueError("no 'sha256' digest")
    if not isinstance(record.get(IDS_KEY), list):
        raise ValueError(f"no '{IDS_KEY}' list")
    return record


def array_rows(path: str, array_key: str) -> int:
    """Row count of an array on disk, read without loading its contents."""
    if array_key == COUPLING_ARTIFACT[0]:
        return matrix_shape(path)[0]
    return int(np.load(path, mmap_mode="r").shape[0])


def matrix_shape(path: str) -> tuple[int, int]:
    """Shape of a ``scipy.sparse.save_npz`` matrix, from its ``shape`` member."""
    with np.load(path, allow_pickle=False) as npz:
        if "shape" in npz.files:
            shape = tuple(int(v) for v in npz["shape"])
            return shape[0], shape[1] if len(shape) > 1 else shape[0]
    import scipy.sparse as sp
    rows, cols = sp.load_npz(path).shape
    return int(rows), int(cols)


# ── The guard ────────────────────────────────────────────────────────────────

@dataclass
class Check:
    """The verdict on one guarded artifact."""
    artifact_key: str
    config_key: str
    path: str
    record: str
    status: str = ALIGNED
    rows: int | None = None
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.artifact_key} ({self.path}, {self.config_key})"

    @property
    def failed(self) -> bool:
        return self.status in (UNRECORDED, DIVERGED)


@dataclass
class Report:
    corpus_table: str | None
    corpus_rows: int | None
    checks: list[Check]
    # The corpus has no usable identity: nothing could be checked.
    corpus_problems: list[str] = field(default_factory=list)
    # The corpus tables disagree with each other; the arrays were still checked.
    corpus_divergences: list[str] = field(default_factory=list)
    disabled: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (not self.corpus_problems and not self.corpus_divergences
                and not any(c.failed for c in self.checks))

    @property
    def divergences(self) -> list[str]:
        return [*self.corpus_divergences,
                *(f"{c.label}: {p}" for c in self.checks for p in c.problems)]


def guarded(cfg) -> list[tuple[str, str]]:
    """``(array key, configuration key)`` for everything the guard checks."""
    targets = [(SPACE_ARTIFACTS[name][0], f"[spaces.{name}]")
               for name in cfg.enabled_spaces]
    targets.append((COUPLING_ARTIFACT[0], f"[artifacts].{COUPLING_ARTIFACT[0]}"))
    return targets


def first_divergence(recorded, corpus, *, left: str, right: str) -> str | None:
    """Both counts when they differ, else the first differing row and paper_id."""
    if len(recorded) != len(corpus):
        return (f"row count differs — {left} has {len(recorded)}, "
                f"{right} has {len(corpus)}")
    problems = paper_identity.compare_id_sequences(
        recorded, corpus, left=left, right=right)
    if not problems:
        return None
    rest = len(problems) - 1
    more = f" ({rest} more row(s) differ)" if rest else ""
    return f"order differs at {problems[0]}{more}"


def check_artifact(cfg, array_key: str, config_key: str,
                   corpus_ids: list[str]) -> Check:
    path = cfg.artifact(array_key)
    check = Check(array_key, config_key, path, record_path(cfg, array_key))
    n_corpus = len(corpus_ids)

    if not os.path.exists(path):
        check.status = NOT_BUILT
        if os.path.exists(check.record):
            check.notes.append(f"a build record {check.record} exists for an "
                               "array that does not")
        return check

    try:
        check.rows = array_rows(path, array_key)
    except Exception as exc:                          # unreadable array
        check.status = DIVERGED
        check.problems.append(f"array cannot be read — {exc}; "
                              f"rebuild it with {REBUILD_SCRIPT}")
        return check

    if array_key == COUPLING_ARTIFACT[0]:
        rows, cols = matrix_shape(path)
        if rows != cols:
            check.problems.append(f"matrix is not square — {rows} rows, {cols} columns")

    if check.rows != n_corpus:
        check.problems.append(f"row count differs — array has {check.rows}, "
                              f"corpus has {n_corpus}")

    if not os.path.exists(check.record):
        check.status = UNRECORDED
        check.problems.insert(0, (
            f"no build record at {check.record}; an unrecorded array is refused, "
            f"not trusted — rebuild it with {REBUILD_SCRIPT}"))
        return check

    try:
        record = read_build_record(check.record)
    except (OSError, ValueError) as exc:
        check.status = DIVERGED
        check.problems.append(f"build record {check.record} is unusable — {exc}; "
                              f"rebuild with {REBUILD_SCRIPT}")
        return check

    if record["artifact"] != array_key:
        check.problems.append(f"build record {check.record} describes "
                              f"{record['artifact']!r}, not {array_key!r}")
    if record["sha256"] != file_digest(path):
        check.problems.append(
            f"array has changed since its build record was written "
            f"(digest differs) — rebuild with {REBUILD_SCRIPT}")

    recorded = record[IDS_KEY]
    if len(recorded) != check.rows:
        check.problems.append(f"row count differs — array has {check.rows}, "
                              f"build record has {len(recorded)}")
    divergence = first_divergence(recorded, corpus_ids,
                                  left="build record", right="corpus")
    if divergence:
        check.problems.append(divergence)

    if check.problems:
        check.status = DIVERGED
    return check


def corpus_ids(cfg) -> tuple[list[str], str | None, list[str]]:
    """The canonical corpus's identifiers, its table, and what stops using them."""
    try:
        rows, path = paper_identity.corpus_rows(cfg)
    except paper_identity.IdentityError as exc:
        return [], None, [str(exc)]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return [], None, [f"the corpus table cannot be read — {exc}"]
    problems = []
    gap = paper_identity.id_gap(rows, path)
    if gap:
        problems.append(gap)
    ids = [str(row.get(paper_identity.ID_COLUMN) or "").strip() for row in rows]
    counts = Counter(pid for pid in ids if pid)
    duplicated = sorted(pid for pid, n in counts.items() if n > 1)
    if duplicated:
        problems.append(f"{path}: identifier(s) shared by more than one row: "
                        + ", ".join(duplicated[:paper_identity.REPORT_LIMIT]))
    return ids, path, problems


def corpus_table_divergence(cfg, ids: list[str], table: str) -> list[str]:
    """Compare the enriched and canonical tables when both exist.

    :func:`paper_identity.corpus_rows` prefers the enriched table, so after an
    ingest that was not followed by ``find_openalex_ids.py`` the writers embed a
    stale table and a guard reading the same table would call it aligned.
    """
    enriched, canonical = cfg.artifact("openalex"), cfg.artifact("canonical")
    if table != enriched or not os.path.exists(canonical):
        return []
    where = (f"corpus tables {enriched} ([artifacts].openalex) and "
             f"{canonical} ([artifacts].canonical)")
    fix = ("re-run find_openalex_ids.py so the enriched table follows the "
           "canonical corpus")
    try:
        rows = paper_identity.read_table(canonical)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        return [f"{where} cannot be compared — {canonical} cannot be read: "
                f"{exc}; {fix}"]
    gap = paper_identity.id_gap(rows, canonical)
    if gap:
        return [f"{where} cannot be compared — {gap}; {fix}"]
    divergence = first_divergence(
        ids, [str(row.get(paper_identity.ID_COLUMN) or "").strip() for row in rows],
        left="enriched table", right="canonical table")
    return [f"{where} disagree: {divergence}; {fix}"] if divergence else []


def verify(cfg) -> Report:
    """Prove every enabled array and the coupling matrix against the corpus."""
    ids, table, problems = corpus_ids(cfg)
    disabled = [name for name in corpus_config.SPACE_NAMES
                if not cfg.space_enabled(name)]
    if problems:
        return Report(table, len(ids) if table else None, [], problems, [], disabled)
    checks = [check_artifact(cfg, key, config_key, ids)
              for key, config_key in guarded(cfg)]
    return Report(table, len(ids), checks, [],
                  corpus_table_divergence(cfg, ids, table), disabled)


def format_report(report: Report) -> str:
    lines = []
    if report.corpus_table:
        lines.append(f"Canonical corpus: {report.corpus_table} "
                     f"({report.corpus_rows} papers)")
    if report.corpus_problems:
        lines.append("Cannot verify alignment — the corpus itself has no usable "
                     "identity:")
        lines += [f"  - {p}" for p in report.corpus_problems]
        return "\n".join(lines)

    for problem in report.corpus_divergences:
        lines.append(f"  {DIVERGED:>15}  {problem}")
    for check in report.checks:
        rows = f", {check.rows} rows" if check.rows is not None else ""
        lines.append(f"  {check.status:>15}  {check.label}{rows}")
        lines += [f"                   - {p}" for p in check.problems]
        lines += [f"                   note: {n}" for n in check.notes]
    for name in report.disabled:
        lines.append(f"  {'disabled':>15}  [spaces.{name}] — not checked")

    failed = [c for c in report.checks if c.failed]
    built = [c for c in report.checks if c.status != NOT_BUILT]
    if not report.ok:
        scope = f"across {len(failed)} of {len(built)} built artifact(s)"
        if report.corpus_divergences:
            scope += " and the corpus tables"
        lines.append(f"Alignment guard FAILED: {len(report.divergences)} "
                     f"problem(s) {scope}.")
        if any(REBUILD_SCRIPT in p for c in failed for p in c.problems):
            lines.append(f"  Rebuild the arrays with {REBUILD_SCRIPT}, then "
                         "re-run verify_alignment.py.")
    else:
        lines.append(f"Alignment guard passed: {len(built)} artifact(s) aligned"
                     + (f", {len(report.checks) - len(built)} not built"
                        if len(built) != len(report.checks) else "") + ".")
    return "\n".join(lines)
