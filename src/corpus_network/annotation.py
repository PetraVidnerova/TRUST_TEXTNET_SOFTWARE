"""
The annotation plugin: claims, stances and the sources that carry them.

Annotation is optional and **off by default**.  A corpus switches it on in its
configuration and brings its own claim set; nothing about any particular claim
lives in framework code.  Every consumer — the NLI classifier, stance
clustering, the timeline, the viewer and the paper pages — asks
:func:`enabled` first and touches nothing else when it says no: no file is
opened, no control is emitted.

Configuration
-------------
::

    [annotation]
    enabled   = true
    nli_model = "cross-encoder/nli-deberta-v3-large"   # classify_theses.py
    nli_label = "NLI"                                  # its label in the UI

    [[annotation.claims]]
    key   = "open_access_helps"                        # names <key>__stance
    topic = "whether open access increases citations"
    pro   = "Open access increases citations."
    con   = "Open access does not increase citations."
    label = "Open access helps?"                       # optional, short

    [[annotation.sources]]
    name  = "reviewer"                                 # unique, not "nli"
    label = "Reviewer"                                 # optional
    path  = "reviewer_stances.jsonl"                   # relative to the config

:mod:`corpus_config` validates all of it at load: enabled with no claims,
duplicate claim keys, a duplicate or reserved source name, or a source whose
format is not the one below is a ``ConfigError`` before any stage runs.

Sources
-------
A *source* is one set of stances over the corpus.  There are two kinds, read
into one shape — ``{paper_id: {claim_key: (stance, reason)}}`` — so every
consumer treats them alike:

* **the NLI table** (source name ``nli``), the ``annotations`` artifact that
  ``classify_theses.py`` writes: the corpus table plus ``<key>__stance`` and
  ``<key>__score`` columns per claim.  The score becomes the reason text.
* **external files** listed under ``[[annotation.sources]]``, produced
  anywhere — by hand, by another tool, by a language model.  The framework
  reads them; it never generates them.

The documented schema
---------------------
An external source is **JSONL: one JSON object per line, one line per paper
and claim**::

    {"paper_id": "2EEBVZXA", "claim": "open_access_helps", "stance": "opposes", "reason": "…"}

* ``paper_id`` — the paper's stable identifier, the ``paper_id`` column of the
  canonical corpus (the reference manager's own key).  Never a row number.
* ``claim`` — a ``key`` from ``[[annotation.claims]]``.
* ``stance`` — one of ``supports``, ``opposes``, ``neutral``.
* ``reason`` — optional free text: why.  Shown on demand in the viewer and on
  the paper pages.

Blank lines are ignored.  JSONL rather than one JSON array because it streams,
appends, and lets a bad record be reported by its line number.  Files in any
other shape are converted by a corpus-local adapter, never read here.

Joins and reporting
-------------------
Joins are on ``paper_id`` only.  A record naming a paper the corpus does not
hold, or a claim the configuration does not declare, is skipped and counted per
source (:class:`paper_identity.UnmatchedAnnotations`); a malformed record — not
JSON, missing a field, a stance outside the vocabulary — is skipped and
reported with its line number.  Either way the run continues.  A configured
source whose file is absent is reported and left out.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field

from corpus_network import corpus_config
from corpus_network import paper_identity

STANCES = corpus_config.STANCES
NLI_SOURCE = corpus_config.NLI_SOURCE_NAME
ID_COLUMN = paper_identity.ID_COLUMN

# How many malformed-record lines are printed per source before summarising.
_SHOWN_PROBLEMS = 5


class AnnotationOff(RuntimeError):
    """Raised when annotation data is asked for while the plugin is off."""


def enabled(cfg) -> bool:
    """Whether ``[annotation].enabled`` switches the plugin on.

    The only function here a consumer may call with annotation off.
    """
    return cfg.get("annotation.enabled", False) is True


def off_reason() -> str:
    """One sentence saying why an annotation stage did nothing."""
    return ("annotation is off ([annotation].enabled = false in the corpus "
            "configuration) — nothing to do")


def _require(cfg) -> None:
    if not enabled(cfg):
        raise AnnotationOff(off_reason())


def claims(cfg) -> list[dict]:
    """The configured claim set, in declaration order.

    Each entry is ``{"key", "topic", "pro", "con", "label"}``; ``label`` falls
    back to ``key`` when the configuration gives none.
    """
    _require(cfg)
    out = []
    for claim in cfg.get("annotation.claims", []):
        entry = {k: str(claim[k]).strip() for k in ("key", "topic", "pro", "con")}
        entry["label"] = str(claim.get("label") or entry["key"]).strip()
        out.append(entry)
    return out


def stance_column(key: str) -> str:
    return f"{key}__stance"


def score_column(key: str) -> str:
    return f"{key}__score"


def nli_table_path(cfg) -> str:
    """Where ``classify_theses.py`` writes, and the NLI source is read from."""
    return cfg.artifact("annotations")


def source_specs(cfg) -> list[dict]:
    """Every source the configuration names, NLI first, without opening any.

    Each is ``{"name", "label", "path", "kind"}`` with ``kind`` ``"nli"`` or
    ``"jsonl"``.
    """
    _require(cfg)
    specs = [{"name": NLI_SOURCE,
              "label": str(cfg.get("annotation.nli_label") or "NLI"),
              "path": nli_table_path(cfg), "kind": "nli"}]
    for entry in cfg.get("annotation.sources", []):
        name = str(entry["name"])
        specs.append({"name": name,
                      "label": str(entry.get("label") or name),
                      "path": cfg.input_path(str(entry["path"])),
                      "kind": "jsonl"})
    return specs


@dataclass
class Source:
    """One loaded source: ``data`` is ``{paper_id: {claim: (stance, reason)}}``."""
    name: str
    label: str
    path: str
    kind: str
    data: dict = field(default_factory=dict)
    problems: list = field(default_factory=list)

    @property
    def n_stances(self) -> int:
        return sum(len(per) for per in self.data.values())


def _read_jsonl(src: Source, known: set, claim_keys: set,
                unmatched: paper_identity.UnmatchedAnnotations) -> None:
    seen: dict[tuple, int] = {}
    with open(src.path, encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rec = json.loads(text)
            except json.JSONDecodeError as exc:
                src.problems.append(f"line {line_no}: not valid JSON ({exc.msg})")
                continue
            if not isinstance(rec, dict):
                src.problems.append(f"line {line_no}: not a JSON object")
                continue
            missing = [k for k in ("paper_id", "claim", "stance")
                       if not isinstance(rec.get(k), str) or not rec[k].strip()]
            if missing:
                src.problems.append(
                    f"line {line_no}: missing or non-string "
                    + ", ".join(repr(k) for k in missing))
                continue
            paper_id = rec["paper_id"].strip()
            claim = rec["claim"].strip()
            stance = rec["stance"].strip()
            if stance not in STANCES:
                src.problems.append(
                    f"line {line_no}: stance {stance!r} is not one of "
                    + ", ".join(STANCES))
                continue
            reason = rec.get("reason", "")
            if reason is None:
                reason = ""
            if not isinstance(reason, str):
                src.problems.append(f"line {line_no}: 'reason' must be a string")
                continue
            if claim not in claim_keys:
                unmatched.record(src.name, claim, kind="claim")
                continue
            if paper_id not in known:
                unmatched.record(src.name, paper_id, kind="paper")
                continue
            if (paper_id, claim) in seen:
                src.problems.append(
                    f"line {line_no}: repeats {paper_id} / {claim} from line "
                    f"{seen[(paper_id, claim)]} — the later record wins")
            seen[(paper_id, claim)] = line_no
            src.data.setdefault(paper_id, {})[claim] = (stance, reason)


def _read_nli_table(src: Source, known: set, claim_keys: list,
                    unmatched: paper_identity.UnmatchedAnnotations) -> None:
    with open(src.path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        if ID_COLUMN not in columns:
            src.problems.append(
                f"carries no {ID_COLUMN!r} column, so no row can be joined to a "
                "paper — re-run classify_theses.py")
            return
        present = [k for k in claim_keys if stance_column(k) in columns]
        foreign = sorted(c[: -len("__stance")] for c in columns
                         if c.endswith("__stance")
                         and c[: -len("__stance")] not in claim_keys)
        # Line 1 is the header, so data row n is line n + 1.
        for line_no, row in enumerate(reader, 2):
            paper_id = str(row.get(ID_COLUMN) or "").strip()
            for key in foreign:
                if str(row.get(stance_column(key)) or "").strip():
                    unmatched.record(src.name, key, kind="claim")
            if not paper_id or paper_id not in known:
                if any(str(row.get(stance_column(k)) or "").strip() for k in present):
                    unmatched.record(src.name, paper_id or f"(blank, line {line_no})",
                                     kind="paper")
                continue
            for key in present:
                stance = str(row.get(stance_column(key)) or "").strip()
                if not stance:
                    continue
                if stance not in STANCES:
                    src.problems.append(
                        f"line {line_no}: {stance_column(key)} {stance!r} is not "
                        "one of " + ", ".join(STANCES))
                    continue
                score = str(row.get(score_column(key)) or "").strip()
                try:
                    reason = f"confidence {float(score):.2f}" if score else ""
                except ValueError:
                    reason = ""
                src.data.setdefault(paper_id, {})[key] = (stance, reason)


def load_sources(cfg, paper_ids, *, only=None, printer=print) -> list[Source]:
    """Read every available source, joined on ``paper_id``.

    ``paper_ids`` is the corpus's identifiers; ``only`` restricts the read to
    the named sources.  Returns the sources that could be read, in
    configuration order (NLI first), each carrying
    ``{paper_id: {claim: (stance, reason)}}``.  Absent files, unknown papers,
    unknown claims and malformed records are reported through ``printer`` and
    skipped — none of them stops the run.
    """
    _require(cfg)
    claim_keys = [c["key"] for c in claims(cfg)]
    known = {str(pid).strip() for pid in paper_ids if str(pid or "").strip()}
    specs = source_specs(cfg)
    if only is not None:
        wanted = set(only)
        specs = [s for s in specs if s["name"] in wanted]

    if not known:
        printer("  No paper identifiers available — annotation sources omitted. "
                "Run migrate_identity.py to attach identifiers.")
        return []

    loaded: list[Source] = []
    unmatched = paper_identity.UnmatchedAnnotations()
    for spec in specs:
        if not os.path.exists(spec["path"]):
            if spec["kind"] == "nli":
                printer(f"  {spec['name']}: {spec['path']} not found — run "
                        "classify_theses.py to add the NLI source")
            else:
                printer(f"  {spec['name']}: configured source {spec['path']} "
                        "not found — skipped")
            continue
        src = Source(**spec)
        if src.kind == "nli":
            _read_nli_table(src, known, claim_keys, unmatched)
        else:
            _read_jsonl(src, known, set(claim_keys), unmatched)
        printer(f"  {src.name} ({src.label}): {src.n_stances} stance(s) for "
                f"{len(src.data)} paper(s) from {src.path}")
        if src.problems:
            printer(f"    {len(src.problems)} malformed record(s) skipped:")
            for problem in src.problems[:_SHOWN_PROBLEMS]:
                printer(f"      {problem}")
            if len(src.problems) > _SHOWN_PROBLEMS:
                printer(f"      … and {len(src.problems) - _SHOWN_PROBLEMS} more")
        if src.data:
            loaded.append(src)
        else:
            printer(f"    {src.name}: nothing usable — left out")

    if unmatched.total:
        printer(f"  {unmatched.total} annotation record(s) name a paper or claim "
                "absent from this corpus — skipped:")
        unmatched.report(printer)
    return loaded
