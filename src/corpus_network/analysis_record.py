"""
Registry and provenance for the analysis stages (clustering, topic modelling).

Three things live here, shared by ``cluster_papers.py``, ``topic_model.py`` and
``export_paper_pages.py``:

* :data:`METHODS` — one entry per ``cluster_*`` column: the representation
  space it is computed from (``None`` for the keyword and stance methods, which
  use no space), the method, its display label, the artifact key of its topic
  label file (topic columns only) and whether it belongs to the annotation
  plugin.  Its order is the order paper pages list the columns in.
* :func:`space_array` — the one way an analysis stage obtains a space's array.
  It honours ``[spaces.<name>].enabled``, and proves the array against the
  clusters table's ``paper_id`` sequence with the alignment guard before
  anything is fitted.  A disabled or unbuilt space asked for by name is
  refused; under ``all`` it is skipped, with the reason returned for printing.
  A diverged array — or one with no build record — is always refused.
* :func:`write` — writes the clusters table and then its provenance record
  (the ``clusters_record`` artifact), which says for each computed column which
  space, method and parameters produced it and a digest of the input it was
  computed from.  Entries of columns no longer in the table are pruned.  Both
  writes are atomic, and the old record is removed before the table is
  replaced, so a run that dies between the two leaves a table without a record
  rather than a record describing some other table.

Record shape::

    {"format": 1, "table": "{prefix}_clusters.csv", "columns": {
      "cluster_louvain_tfidf": {"space": "lexical", "method": "louvain",
        "params": {"strategy": "threshold", "threshold": 0.1, "seed": 42},
        "input": "{prefix}_lexical_embeddings.npy", "input_sha256": "…",
        "written_by": "cluster_papers.py", "written_at": "…"}}}

Topic entries add ``"labels"``: the label file written beside the column.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from corpus_network import alignment
from corpus_network import annotation
from corpus_network import corpus_config

RECORD_FORMAT = 1

HDBSCAN = "umap_hdbscan"
LOUVAIN = "louvain"
BERTOPIC = "bertopic"
STANCE_HDBSCAN = "hdbscan"

# What rebuilds each space's array, named in a refusal or a skip.
BUILD_STEP = {
    "semantic": "embed_specter2.py",
    "finetuned": "finetune_specter2.py, then embed_specter2.py --finetuned",
    "lexical": "embed_tfidf.py",
}


@dataclass(frozen=True)
class Method:
    column: str
    space: str | None          # None: computed from no representation space
    method: str
    label: str                 # shown on the paper pages
    labels_key: str | None = None      # artifact key of the topic-label file
    annotation_only: bool = False      # belongs to the annotation plugin


_METHODS = [
    Method("cluster_embeddings", "semantic", HDBSCAN, "Embeddings (HDBSCAN)"),
    Method("cluster_keywords", None, HDBSCAN, "Keywords (HDBSCAN)"),
    Method("cluster_stance", None, STANCE_HDBSCAN, "Stance (HDBSCAN)",
           annotation_only=True),
    Method("cluster_louvain_embeddings", "semantic", LOUVAIN, "Louvain / embeddings"),
    Method("cluster_louvain_keywords", None, LOUVAIN, "Louvain / keywords"),
    Method("cluster_topic", "semantic", BERTOPIC, "BERTopic",
           labels_key="topic_labels"),
    Method("cluster_embeddings_ft", "finetuned", HDBSCAN, "Embeddings FT (HDBSCAN)"),
    Method("cluster_louvain_embeddings_ft", "finetuned", LOUVAIN,
           "Louvain / embeddings FT"),
    Method("cluster_topic_ft", "finetuned", BERTOPIC, "BERTopic (fine-tuned)",
           labels_key="topic_labels_ft"),
    Method("cluster_tfidf", "lexical", HDBSCAN, "TF-IDF (HDBSCAN)"),
    Method("cluster_louvain_tfidf", "lexical", LOUVAIN, "Louvain / TF-IDF"),
    Method("cluster_topic_tfidf", "lexical", BERTOPIC, "BERTopic (TF-IDF)",
           labels_key="topic_labels_lexical"),
]
METHODS: dict[str, Method] = {m.column: m for m in _METHODS}


def active(cfg, method: Method) -> bool:
    """Whether ``method`` may appear at all under this configuration."""
    if method.annotation_only and not annotation.enabled(cfg):
        return False
    return method.space is None or cfg.space_enabled(method.space)


def shown(cfg) -> list[Method]:
    """The methods a consumer may show, in registry order."""
    return [m for m in _METHODS if active(cfg, m)]


# ── Obtaining a space's array ────────────────────────────────────────────────

@dataclass
class SpaceArray:
    space: str
    array: np.ndarray
    path: str
    sha256: str


def check_space(cfg, space: str, table_ids, *, requested: bool,
                table: str = "the clusters table",
                skip_diverged: bool = False) -> str | alignment.Check:
    """Prove ``space``'s array against ``table_ids``, loading nothing.

    Returns the passing :class:`alignment.Check`, or — for a space that is
    disabled or not built and was *not* asked for by name — the reason it is
    skipped.  Everything else is refused through :func:`corpus_config.fail`:
    a disabled or unbuilt space asked for by name, a diverged or unrecorded
    array, and a table whose papers cannot be identified at all.

    ``skip_diverged`` is for a consumer that can leave one space out and still
    produce something true — the viewer, which omits that mode.  There a
    diverged or unrecorded array, and a table without verified identifiers,
    return the guard's own reason instead of refusing; the verdict itself is
    the same.
    """
    def refuse(reason: str) -> str:
        if skip_diverged and not requested:
            return reason
        corpus_config.fail(reason)

    where = f"[spaces.{space}]"
    if not cfg.space_enabled(space):
        reason = f"{where}.enabled = false"
        if requested:
            corpus_config.fail(f"the {space} space is disabled ({reason}) — "
                               f"enable it, then build it with {BUILD_STEP[space]}")
        return reason
    array_key = alignment.SPACE_ARTIFACTS[space][0]
    path = cfg.artifact(array_key)
    if not os.path.exists(path):
        reason = f"{where} has no array at {path} — build it with {BUILD_STEP[space]}"
        if requested:
            corpus_config.fail(reason)
        return reason
    ids = [str(v or "").strip() for v in (table_ids or [])]
    if not ids or not all(ids):
        return refuse(
            f"the {space} space cannot be used: {table} carries no verified "
            "paper_id for every row, so its array cannot be proven to describe "
            "these papers in this order — run migrate_identity.py")
    check = alignment.check_artifact(cfg, array_key, where, ids)
    if check.status == alignment.NOT_BUILT:          # vanished since the look
        reason = (f"{where} has no array at {check.path} — build it with "
                  f"{BUILD_STEP[space]}")
        if requested:
            corpus_config.fail(reason)
        return reason
    if check.failed:
        return refuse(
            f"the {space} array {check.path} is not aligned with {table}: "
            + "; ".join(check.problems)
            + f" — rebuild it with {BUILD_STEP[space]} "
            f"(or {alignment.REBUILD_SCRIPT}); if {table} itself predates the "
            "current corpus, running cluster_papers.py with no --method "
            "rebuilds it from the index")
    return check


def load_checked(check: alignment.Check, space: str) -> SpaceArray:
    """Load the array a passing :func:`check_space` vouched for."""
    record = alignment.read_build_record(check.record)
    return SpaceArray(space, np.load(check.path), check.path, record["sha256"])


def space_array(cfg, space: str, table_ids, *, requested: bool,
                table: str = "the clusters table") -> SpaceArray | str:
    """``space``'s array proven against ``table_ids``, or a skip reason.

    See :func:`check_space` for what is refused.  The digest returned is the
    one in the array's build record, which the guard has just matched against
    the file on disk.
    """
    check = check_space(cfg, space, table_ids, requested=requested, table=table)
    if isinstance(check, str):
        return check
    return load_checked(check, space)


# ── Disabled columns ─────────────────────────────────────────────────────────

def drop_disabled(cfg, df, printer=print):
    """Drop every column whose space is disabled, or whose plugin is off.

    A column left by an earlier run must not be carried forward once what
    produced it is switched off.  Returns the table.
    """
    stale = [m for m in _METHODS if m.column in df.columns and not active(cfg, m)]
    for m in stale:
        why = ("annotation is off" if m.annotation_only
               else f"[spaces.{m.space}].enabled = false")
        printer(f"  dropped the stale {m.column} column: {why}")
    return df.drop(columns=[m.column for m in stale]) if stale else df


# ── Provenance ───────────────────────────────────────────────────────────────

def entry(method: Method, params: dict, input_path: str, input_sha256: str,
          *, labels: str | None = None) -> dict:
    """One column's provenance, stamped with the script and time."""
    out = {
        "space": method.space,
        "method": method.method,
        "params": params,
        "input": input_path,
        "input_sha256": input_sha256,
        "written_by": os.path.basename(sys.argv[0]) if sys.argv and sys.argv[0] else None,
        "written_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if labels is not None:
        out["labels"] = labels
    return out


def file_entry(method: Method, params: dict, path: str, **kwargs) -> dict:
    """An entry whose input is a file digested here (keywords, NLI table)."""
    return entry(method, params, path, alignment.file_digest(path), **kwargs)


def record_path(cfg) -> str:
    return cfg.artifact("clusters_record")


def read(cfg) -> dict:
    """The current record, or an empty one when absent or unreadable."""
    path = record_path(cfg)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        print(f"  warning: {path} is unreadable ({exc}) — it will be rewritten "
              "with this run's entries only")
        return {}
    if not isinstance(data, dict) or data.get("format") != RECORD_FORMAT \
            or not isinstance(data.get("columns"), dict):
        print(f"  warning: {path} is not a format-{RECORD_FORMAT} clusters record "
              "— it will be rewritten with this run's entries only")
        return {}
    return data


def _atomic_write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def write(cfg, df, entries: dict[str, dict]) -> str:
    """Write the clusters table, then its provenance record.

    ``entries`` are this run's computed columns; earlier entries are kept for
    columns still in the table and pruned for columns that are not.  Returns
    the record's path.
    """
    table = cfg.artifact("clusters")
    path = record_path(cfg)
    previous = read(cfg).get("columns", {})
    columns = {col: e for col, e in previous.items() if col in df.columns}
    for col, e in entries.items():
        if col not in df.columns:
            raise ValueError(f"provenance given for {col}, which is not in the table")
        columns[col] = e

    cfg.ensure_output_dir()
    # The new table is written aside first; only once it is complete does the
    # old record go (it describes the old table), then the table is swapped in.
    tmp = table + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(df.to_csv(index=False))
    if os.path.exists(path):
        os.remove(path)
    os.replace(tmp, table)

    ordered = {col: columns[col] for col in df.columns if col in columns}
    payload = {"format": RECORD_FORMAT, "table": table, "columns": ordered}
    _atomic_write_text(path, json.dumps(payload, indent=1, ensure_ascii=False) + "\n")
    return path
