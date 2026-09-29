"""
Stable paper identity.

A paper's identity is its identifier, not its position in a CSV.  That
identifier is assigned at ingest from the source column named by
``[source.fields].key``, written to the canonical corpus CSV as the
``paper_id`` column (:data:`corpus_config.PAPER_ID_FIELD`), and carried from
there into the index, the cluster table, the coupling pairs and the exports.
Every join — external annotations especially — goes through it.

Row order is still how the numpy arrays are addressed: embedding row *i* and
coupling-matrix row *i* belong to index row *i*.  That remains true, but it is
now an implementation detail of the arrays rather than the definition of who a
paper is, and the index CSV is the authority that maps one to the other.

This module holds everything that has to agree about identity:

* :func:`validate_ids` — ingest's refusal: a row with no identifier, or two
  rows sharing one, is reported with counts and a locating detail, never
  silently positioned.
* :func:`write_index` / :data:`INDEX_FIELDS` — one definition of the index
  schema, shared by every embedding space so their indexes stay interchangeable.
* :func:`corpus_rows` / :func:`build_index` — the one definition of which table
  gets embedded and of the index projected from it, shared by both embedders so
  the rule cannot exist in three copies that drift.
* :func:`compare_rows` / :func:`verify_index` — the row-for-row check that must
  pass before an existing index is rewritten without its array, so a regenerated
  index can never be silently misaligned with the array beside it.
* :func:`index_path` — which index CSV is the authority: the semantic space's
  when that space is enabled and built, otherwise the lexical space's, then the
  fine-tuned one's.  Every core-path reader of "the index" goes through it, so
  a corpus without the semantic space still has one (export_gephi.py and
  comparison.py still read the semantic index directly — deferred).
* :func:`paper_pages` — the single authority both exporters name per-paper pages
  from, so a link and the file it points at cannot come from different tables.
* :func:`attach_ids` — attaches identifiers to a legacy table that has none, by
  verification rather than by trusting its row order.
* :func:`page_stems` — deterministic, filesystem-safe per-paper page filenames.
* :class:`CanonicalOrder` — the order order-sensitive analysis runs in, derived
  from the identifiers alone, so a clustering is a function of which papers are
  in the corpus rather than of the order they were ingested in.
"""
from __future__ import annotations

import csv
import hashlib
import os
import re
from collections.abc import Sequence

from corpus_network import corpus_config

ID_COLUMN = corpus_config.PAPER_ID_FIELD

# The index schema, one definition for every representation space.  ``row_index``
# addresses the arrays; ``paper_id`` says which paper that row is.
INDEX_FIELDS = ["row_index", ID_COLUMN,
                "authors", "year", "title", "doi", "openalex_id"]

# Columns compared when deciding whether two tables describe the same papers in
# the same order, for tables that carry no identifier yet.  Title and DOI alone
# are not unique in a real bibliography — the reference corpus has three rows
# sharing one short generic title with no DOI, and two more sharing a title —
# so authors and year join the key.  Even then it can be ambiguous, which is
# why :func:`compare_rows` refuses rather than guessing when it is.
VERIFY_COLUMNS = ("authors", "year", "title", "doi")

# How many offending rows a refusal lists before summarising the rest.
REPORT_LIMIT = 10


class IdentityError(Exception):
    """Raised when identity cannot be established or verified."""


# ── Assigning and validating identifiers ─────────────────────────────────────

def _locator(row: dict, line: int) -> str:
    detail = f"line {line}"
    title = str(row.get("title") or "").strip()
    if title:
        detail += f' ("{title[:70]}")'
    return detail


def _summarise(items: list[str]) -> str:
    shown = items[:REPORT_LIMIT]
    text = "".join(f"\n    - {item}" for item in shown)
    if len(items) > len(shown):
        text += f"\n    - … and {len(items) - len(shown)} more"
    return text


def validate_ids(rows: Sequence[dict], *, source_column: str,
                 id_column: str = ID_COLUMN, lines: Sequence[int] | None = None,
                 first_data_line: int = 2) -> list[str]:
    """Return the identifiers of ``rows``, or raise naming what is wrong.

    ``rows`` are canonical rows, already carrying ``id_column``.  A row without
    an identifier and two rows sharing one are both refusals: the alternative is
    to fall back on row position, which is the defect identity exists to remove.

    ``lines`` are the source file lines the rows came from — pass
    ``reader.line_num`` per row, since an abstract containing a newline makes a
    record span several lines and any arithmetic on the row number then points
    the reader at the wrong place.  Without it the report assumes one line per
    record starting at ``first_data_line``.
    """
    missing: list[str] = []
    seen: dict[str, str] = {}
    duplicates: dict[str, list[str]] = {}

    for offset, row in enumerate(rows):
        line = (lines[offset] if lines is not None and offset < len(lines)
                else first_data_line + offset)
        paper_id = str(row.get(id_column) or "").strip()
        if not paper_id:
            missing.append(_locator(row, line))
            continue
        if paper_id in seen:
            duplicates.setdefault(paper_id, [seen[paper_id]]).append(_locator(row, line))
        else:
            seen[paper_id] = _locator(row, line)

    problems = []
    if missing:
        problems.append(
            f"{len(missing)} of {len(rows)} rows have no identifier in source "
            f"column {source_column!r}:" + _summarise(missing))
    if duplicates:
        collisions = [f"{pid!r}: " + "; ".join(locs)
                      for pid, locs in duplicates.items()]
        n_rows = sum(len(locs) for locs in duplicates.values())
        problems.append(
            f"{len(duplicates)} identifier(s) are shared by {n_rows} rows:"
            + _summarise(collisions))
    if problems:
        raise IdentityError(
            "\n  ".join(["cannot assign a stable identifier to every paper"] + problems)
            + f"\n  Every row needs a unique value in {source_column!r} "
              "([source.fields].key); identity cannot fall back on row order.")

    return [str(row.get(id_column) or "").strip() for row in rows]


# ── Index CSVs ───────────────────────────────────────────────────────────────

def index_rows(rows: Sequence[dict]) -> list[dict]:
    """Project corpus rows onto the index schema, in their existing order."""
    return [{"row_index": i,
             **{field: str(row.get(field, "") or "") for field in INDEX_FIELDS[1:]}}
            for i, row in enumerate(rows)]


def write_index(path: str, rows: Sequence[dict]) -> None:
    """Write an index CSV.  ``rows`` may be corpus rows or index rows."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({**row, "row_index": row.get("row_index", i)})


def read_table(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def corpus_rows(cfg) -> tuple[list[dict], str]:
    """Load the corpus table the embedding steps embed, and say which it was.

    The OpenAlex-enriched table when it exists, the canonical CSV otherwise —
    exactly the precedence ``embed_specter2.py`` and ``embed_tfidf.py`` use, so
    an index rebuilt here is the index they would have written.
    """
    enriched = cfg.artifact("openalex")
    canonical = cfg.artifact("canonical")
    path = enriched if os.path.exists(enriched) else canonical
    if not os.path.exists(path):
        raise IdentityError(
            f"no corpus table to build an index from: neither {enriched} nor "
            f"{canonical} exists (run csv2csv.py first)")
    return read_table(path), path


def build_index(path: str, rows: Sequence[dict], *, verify: bool,
                printer=print) -> list[dict]:
    """Project corpus rows onto the index schema and write them to ``path``.

    One definition shared by every embedding space, so the semantic and lexical
    indexes cannot drift apart in schema or in the rule that produced them.

    ``verify`` compares against the index already on disk first and raises on
    any mismatch.  That belongs to the ``--index-only`` path, where the array
    beside the index is *not* being rewritten and so must stay aligned with it.
    On the full embed path the array and the index are written together from the
    same rows and cannot disagree, so verifying there would only refuse
    legitimate re-embeds — a bibliography that gained a paper, for instance.
    """
    rebuilt = index_rows(rows)
    if verify:
        problems = verify_index(path, rebuilt)
        if problems:
            raise IdentityError(describe_problems(
                problems, f"rebuilt index does not match {path}"))
    gap = id_gap(list(rows), "the corpus table")
    if gap:
        printer(f"  warning: {gap} — re-run csv2csv.py, or migrate_identity.py "
                "to attach identifiers to the existing artifacts")
    write_index(path, rebuilt)
    return rebuilt


# ── Row-for-row verification ─────────────────────────────────────────────────

def _norm(value) -> str:
    if value is None or (isinstance(value, float) and value != value):   # NaN
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def _key_of(row: dict, columns: Sequence[str]) -> tuple:
    return tuple(_norm(row.get(column)) for column in columns)


def _ambiguous_keys(rows: Sequence[dict], columns: Sequence[str],
                    where: str) -> list[str]:
    """Report content keys that more than one row shares.

    A non-unique key cannot establish that two tables are in the same order:
    swap two rows that share one and the comparison still passes, which is how a
    legacy table would end up with two papers' identifiers exchanged.
    """
    counts: dict[tuple, int] = {}
    for row in rows:
        key = _key_of(row, columns)
        counts[key] = counts.get(key, 0) + 1
    shared = {key: n for key, n in counts.items() if n > 1}
    if not shared:
        return []
    listing = [f"{n} rows share {' | '.join(part[:40] for part in key)!r}"
               for key, n in shared.items()]
    return [f"{where}: {', '.join(columns)} is not unique — "
            + "; ".join(listing[:REPORT_LIMIT])
            + " (cannot prove the row order by content alone; "
              "run csv2csv.py so every row carries an identifier)"]


def compare_rows(existing: Sequence[dict], rebuilt: Sequence[dict], *,
                 columns: Sequence[str] = VERIFY_COLUMNS,
                 left: str = "existing", right: str = "rebuilt") -> list[str]:
    """Compare two tables row-for-row; return the mismatches.

    An empty result means the two describe the same papers in the same order,
    which is the only condition under which one may be written over the other.

    When both tables already carry identifiers the comparison is on those: they
    are unique by construction, so it is exact.  Only when one side has none
    does it fall back on the content key — and then a key shared by two rows is
    itself a mismatch, because it cannot tell a preserved order from a swap.
    """
    problems: list[str] = []
    if len(existing) != len(rebuilt):
        problems.append(f"row count differs: {left} has {len(existing)}, "
                        f"{right} has {len(rebuilt)}")

    if _has_ids(existing) and _has_ids(rebuilt):
        compare_on: Sequence[str] = (ID_COLUMN,)
    else:
        compare_on = columns
        for rows, where in ((existing, left), (rebuilt, right)):
            problems += _ambiguous_keys(rows, columns, where)

    for i in range(min(len(existing), len(rebuilt))):
        for column in compare_on:
            a, b = _norm(existing[i].get(column)), _norm(rebuilt[i].get(column))
            if a != b:
                problems.append(
                    f"row {i}: {column} differs — {left} {a[:60]!r} vs {right} {b[:60]!r}")
                break
    return problems


def verify_index(path: str, rebuilt: Sequence[dict], **kwargs) -> list[str]:
    """Verify a rebuilt index against the one already on disk.

    A missing index is not a mismatch — there is nothing yet to disagree with.
    """
    if not os.path.exists(path):
        return []
    return compare_rows(read_table(path), rebuilt, left=path, right="rebuilt", **kwargs)


def describe_problems(problems: Sequence[str], what: str) -> str:
    return (f"{what}: {len(problems)} mismatch(es)" + _summarise(list(problems))
            + "\n  Refusing to guess. The arrays are addressed by row order, so "
              "writing a differently ordered table over this one would misalign "
              "every paper. Re-run the pipeline from ingest instead.")


# ── Attaching identifiers to a table that has none ───────────────────────────

def _has_ids(rows: Sequence[dict]) -> bool:
    return bool(rows) and not missing_id_rows(rows)


def missing_id_rows(rows: Sequence[dict]) -> list[int]:
    """Row positions carrying no identifier."""
    return [i for i, row in enumerate(rows)
            if not str(row.get(ID_COLUMN) or "").strip()]


def id_gap(rows: Sequence[dict], where: str) -> str | None:
    """Say what is wrong with ``rows``' identifiers, or None if nothing is.

    A table with the column but blank cells in it is a different complaint from
    a table without the column at all, and saying "carries no 'paper_id' column"
    about the former sends the reader looking for the wrong thing.
    """
    if not rows:
        return f"{where}: no rows"
    if ID_COLUMN not in rows[0]:
        return f"{where}: carries no {ID_COLUMN!r} column"
    blank = missing_id_rows(rows)
    if blank:
        shown = ", ".join(str(i) for i in blank[:REPORT_LIMIT])
        more = f", … and {len(blank) - REPORT_LIMIT} more" if len(blank) > REPORT_LIMIT else ""
        return (f"{where}: {len(blank)} of {len(rows)} rows have a blank "
                f"{ID_COLUMN!r} (row {shown}{more})")
    return None


def attach_ids(rows: Sequence[dict], cfg, *, table: str = "table",
               strict: bool = False) -> tuple[list[dict], str | None, list[str]]:
    """Ensure every row of ``rows`` carries an identifier.

    Returns ``(rows, how, problems)``.  ``how`` is ``"present"`` when the table
    already had them, the path of the table they were taken from when they were
    attached, or ``None`` when identity could not be established — in which case
    ``problems`` says why.

    Identifiers are never attached on trust: the donor table must match
    row-for-row on title and DOI first.  With ``strict`` the failure raises
    instead of being reported.
    """
    rows = [dict(row) for row in rows]
    if _has_ids(rows):
        return rows, "present", []

    problems: list[str] = []
    for path in (index_path(cfg), cfg.artifact("openalex"),
                 cfg.artifact("canonical")):
        if path is None or not os.path.exists(path):
            continue
        donor = read_table(path)
        gap = id_gap(donor, path)
        if gap:
            problems.append(gap)
            continue
        mismatches = compare_rows(rows, donor, left=table, right=path)
        if mismatches:
            problems.append(f"{path}: {mismatches[0]}")
            continue
        for row, donor_row in zip(rows, donor):
            row[ID_COLUMN] = str(donor_row[ID_COLUMN]).strip()
        return rows, path, []

    message = (f"cannot attach identifiers to {table}"
               + (_summarise(problems) if problems else
                  "\n    - no table carrying identifiers was found"))
    if strict:
        raise IdentityError(message)
    return rows, None, [message]


def compare_id_sequences(mine: Sequence, theirs: Sequence, *,
                         left: str, right: str) -> list[str]:
    """Compare two identifier sequences position by position."""
    problems: list[str] = []
    if len(mine) != len(theirs):
        problems.append(f"row count differs: {left} has {len(mine)}, "
                        f"{right} has {len(theirs)}")
    for i in range(min(len(mine), len(theirs))):
        a = str(mine[i] or "").strip()
        b = str(theirs[i] or "").strip()
        if a != b:
            problems.append(f"row {i}: {left} holds {a!r}, {right} holds {b!r}")
    return problems


# ── Which index is the authority ─────────────────────────────────────────────

# Where the index authority is looked for, in order: (space, array artifact,
# index artifact).  Every space's index has the one schema above, so any of them
# can map identifier to row.  embed_specter2.py writes the "index" artifact for
# the semantic and the fine-tuned array alike — there is no separate fine-tuned
# index — so that is the fine-tuned space's index too.  The order differs from
# export_html.LAYOUT_ORDER (semantic, fine-tuned, lexical) on purpose: identity
# wants the index most likely to exist — the lexical one needs no model — while
# the layout wants the space that draws best.
INDEX_AUTHORITIES = (("semantic", "semantic_embeddings", "index"),
                     ("lexical", "lexical_embeddings", "lexical_index"),
                     ("finetuned", "finetuned_embeddings", "index"))

# What builds a space's index, named when there is none.
INDEX_BUILD_STEPS = "embed_tfidf.py (lexical) or embed_specter2.py (semantic)"


def index_authority(cfg) -> tuple[str, str] | None:
    """``(space, index path)`` of the index that is the authority, or None.

    The first space in :data:`INDEX_AUTHORITIES` that is enabled and built —
    its array and its index both on disk.  Failing that, the index of the
    first enabled space that has one without its array (``--index-only``): it
    is still a projection of the corpus table.  A corpus with every space
    built, resolves to the semantic index exactly as before.
    """
    enabled = [(space, array_key, index_key)
               for space, array_key, index_key in INDEX_AUTHORITIES
               if cfg.space_enabled(space)]
    for space, array_key, index_key in enabled:
        path = cfg.artifact(index_key)
        if os.path.exists(cfg.artifact(array_key)) and os.path.exists(path):
            return space, path
    for space, _, index_key in enabled:
        path = cfg.artifact(index_key)
        if os.path.exists(path):
            return space, path
    return None


def index_path(cfg) -> str | None:
    """The index CSV that maps identifier to array row, or None when none is built."""
    found = index_authority(cfg)
    return found[1] if found else None


def no_index_message(cfg) -> str:
    """Why there is no index, naming the steps that would build one."""
    looked = ", ".join(sorted({cfg.artifact(key) for space, _, key in INDEX_AUTHORITIES
                               if cfg.space_enabled(space)})) or "none — every space is disabled"
    return ("no representation space is built, so there is no index mapping "
            f"papers to array rows (looked for: {looked}) — build one with "
            f"{INDEX_BUILD_STEPS}")


def verify_alignment_with_index(rows: Sequence[dict], cfg, *,
                                table: str = "table") -> list[str]:
    """Check that ``rows`` occupy the same order as the index, identifier by identifier.

    The index CSV is the authority mapping identifier to array row; a derived
    table that disagrees with it would attribute one paper's embedding, cluster
    or coupling row to another.

    An index that carries no identifiers is *not* silently accepted: that is the
    pre-migration state this check exists for, and reporting "cannot verify"
    lets the caller decide between refusing and falling back, rather than having
    the check pass unconditionally in exactly the case that matters.
    """
    index_path_ = index_path(cfg)
    if index_path_ is None:
        return [f"{no_index_message(cfg)} — cannot verify that {table} is "
                "aligned with the index"]
    index = read_table(index_path_)
    for gap in (id_gap(index, index_path_), id_gap(list(rows), table)):
        if gap:
            return [f"{gap} — cannot verify that {table} is aligned with the index"]

    return compare_id_sequences([row.get(ID_COLUMN) for row in rows],
                                [row.get(ID_COLUMN) for row in index],
                                left=table, right=index_path_)


def ensure_frame_identity(df, cfg, *, table: str = "table", strict: bool = False):
    """Attach identifiers to a pandas table and verify its alignment with the index.

    Returns ``(df, how, problems)`` as :func:`attach_ids` does.  A legacy table
    written before identity existed gains the column here — by verification
    against a table that has it, never by trusting row order — so no array has to
    be regenerated.
    """
    records = df.fillna("").to_dict("records")
    rows, how, problems = attach_ids(records, cfg, table=table, strict=strict)
    if how is not None and how != "present":
        # Write the repaired identifiers back whether the column was absent or
        # merely had blank cells in it — repairing them and then discarding the
        # repair is worse than not trying.
        repaired = [row[ID_COLUMN] for row in rows]
        df = df.copy()
        if ID_COLUMN in df.columns:
            df[ID_COLUMN] = repaired
        else:
            position = 1 if list(df.columns)[:1] == ["row_index"] else 0
            df.insert(position, ID_COLUMN, repaired)
    if how is not None:
        drift = verify_alignment_with_index(
            [{ID_COLUMN: v} for v in df[ID_COLUMN]], cfg, table=table)
        if drift:
            if strict:
                raise IdentityError(describe_problems(
                    drift, f"{table} is not aligned with the index"))
            problems = problems + drift
    return df, how, problems


def reorder_with_id_first(fieldnames: Sequence[str],
                          after: Sequence[str] = ()) -> list[str]:
    """Put ``paper_id`` at the front of a header (or just after ``after``)."""
    rest = [f for f in fieldnames if f != ID_COLUMN and f not in after]
    lead = [f for f in after if f in fieldnames]
    return [*lead, ID_COLUMN, *rest]


# ── Per-paper page filenames ─────────────────────────────────────────────────

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")
# Windows reserves these regardless of extension; cheap to avoid.
_RESERVED = {"con", "prn", "aux", "nul", "clock$"} | {
    f"{name}{i}" for name in ("com", "lpt") for i in range(1, 10)}
MAX_STEM = 100


def sanitize_id(paper_id: str) -> str:
    """A filesystem-safe stem for one identifier, on its own."""
    stem = _UNSAFE.sub("-", str(paper_id).strip()).strip("-._")[:MAX_STEM]
    if not stem or stem.lower() in _RESERVED or set(stem) <= {"."}:
        stem = f"paper-{_fingerprint(paper_id)}"
    return stem


def _fingerprint(paper_id: str) -> str:
    return hashlib.sha1(str(paper_id).encode("utf-8")).hexdigest()[:8]


def page_stems(ids: Sequence[str]) -> list[str]:
    """Page filename stems for a corpus's identifiers, one per paper.

    Sanitising can map two different identifiers onto one stem; when it does,
    every member of the colliding group gets a suffix derived from its own
    identifier.  The result therefore depends only on the set of identifiers and
    not on their order, so a paper's page URL survives a re-ingest that moves it.

    Collisions are counted case-insensitively: macOS and Windows filesystems
    are case-insensitive, so ``ABCD1234`` and ``abcd1234`` are one file there
    even though they are two identifiers, and one page would overwrite the other
    while both were still linked from the graph.
    """
    stems = [sanitize_id(pid) for pid in ids]
    counts: dict[str, int] = {}
    for stem in stems:
        folded = stem.casefold()
        counts[folded] = counts.get(folded, 0) + 1
    stems = [f"{stem}-{_fingerprint(pid)}" if counts[stem.casefold()] > 1 else stem
             for stem, pid in zip(stems, ids)]

    # Two rows carrying the *same* identifier survive the suffix (ingest refuses
    # them, but a legacy table may still hold them); fall back on position so no
    # page silently overwrites another.
    seen: dict[str, int] = {}
    for i, stem in enumerate(stems):
        folded = stem.casefold()
        if folded in seen:
            stems[i] = f"{stem}-{i}"
        seen[folded] = i
    return stems


def page_filenames(ids: Sequence[str]) -> list[str]:
    return [f"{stem}.html" for stem in page_stems(ids)]


def paper_pages(cfg) -> tuple[list[str], list[str], str | None]:
    """The corpus's identifiers and per-paper page filenames, from one authority.

    Both exporters call this — ``export_paper_pages.py`` to name the files it
    writes and ``export_html.py`` to build the links that point at them — so the
    link in the graph and the file on disk are derived from the same table by
    the same rule and cannot disagree.  The index CSV is that table: it is
    already the authority mapping identifier to array row.

    Returns ``(paper_ids, filenames, problem)``.  When the index cannot supply
    identifiers, ``filenames`` are the positional names the exporter used before
    identity existed and ``problem`` says why, so the caller can say so out loud
    instead of silently producing links to files nothing writes.
    """
    path = index_path(cfg)
    if path is None:
        return [], [], f"{no_index_message(cfg)} — cannot name per-paper pages"
    rows = read_table(path)
    gap = id_gap(rows, path)
    if gap:
        return ([str(row.get(ID_COLUMN) or "").strip() for row in rows],
                [f"{i}.html" for i in range(len(rows))], gap)
    ids = [str(row[ID_COLUMN]).strip() for row in rows]
    return ids, page_filenames(ids), None


# ── Annotation joins ─────────────────────────────────────────────────────────

class UnmatchedAnnotations:
    """Counts annotation records that name something the corpus does not have.

    An annotation source is an external artifact: it may cover a different
    vintage of the corpus, or a claim set this configuration no longer declares.
    Those records are skipped, but never silently — per source, the count and
    the offending values are reported so a wholesale mismatch is visible.

    ``kind`` says what was not found: ``"paper"`` (an identifier absent from the
    corpus) or ``"claim"`` (a claim key absent from ``[annotation].claims``).
    """

    KINDS = {"paper": "identifier(s) not in this corpus",
             "claim": "claim key(s) not in the configured claim set"}

    def __init__(self) -> None:
        self.records: dict[tuple[str, str], int] = {}
        self.values: dict[tuple[str, str], set] = {}

    def record(self, source: str, value, kind: str = "paper") -> None:
        if kind not in self.KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        key = (source, kind)
        self.records[key] = self.records.get(key, 0) + 1
        self.values.setdefault(key, set()).add(str(value))

    @property
    def total(self) -> int:
        return sum(self.records.values())

    def count(self, source: str, kind: str = "paper") -> int:
        return self.records.get((source, kind), 0)

    def report(self, printer=print) -> None:
        for (source, kind), count in sorted(self.records.items()):
            unknown = sorted(self.values[(source, kind)])
            shown = ", ".join(unknown[:5])
            more = f", … and {len(unknown) - 5} more" if len(unknown) > 5 else ""
            printer(f"    {source}: {count} record(s) skipped — "
                    f"{len(unknown)} {self.KINDS[kind]} ({shown}{more})")


# ── Canonical analysis order ──────────────────────────────────────────────────

class CanonicalOrder:
    """The order order-sensitive analysis runs in, derived from identifiers.

    Clustering and topic modelling are both order-sensitive: UMAP's kNN graph
    and its SGD depend on the order rows arrive in, and Louvain's greedy passes
    break ties by node insertion order.  Left alone that makes a paper's cluster
    a function of where it happens to sit in the corpus table — the positional
    identity ``paper_id`` exists to remove — so re-ingesting the same corpus in
    a different order would move papers between clusters.

    So the analysis runs in one canonical order, sorted by identifier and
    depending on nothing else, and its per-row results are permuted back into
    the table's own row order before they are written.  Row order still
    addresses the numpy arrays; this permutation stays inside the analysis step,
    and no array, table or written column is reordered by it.

    An order built from unusable identifiers (a legacy table from before
    identity existed, or one with gaps or collisions) is :attr:`usable` False
    and every operation is then the identity function — the caller keeps its
    historical row-order behaviour and is expected to say so out loud.
    """

    def __init__(self, paper_ids=()):
        ids = [str(v or "").strip() for v in paper_ids]
        # Kept so a feature table read from a different CSV can be checked
        # against the identifiers this order was built from.
        self.paper_ids = ids
        if not ids or not all(ids) or len(set(ids)) != len(ids):
            self._order: list[int] | None = None
            self._rank: list[int] | None = None
            self.size = len(ids)
            return
        self._order = sorted(range(len(ids)), key=lambda i: ids[i])
        self._rank = [0] * len(ids)
        for position, row in enumerate(self._order):
            self._rank[row] = position
        self.size = len(ids)

    @property
    def usable(self) -> bool:
        return self._order is not None

    def _mismatch(self, length: int, what: str) -> IdentityError:
        return IdentityError(
            f"cannot run in canonical order: {what} has {length} rows but "
            f"the corpus table has {len(self._order or ())} identifiers — they "
            "describe different corpora; re-run the pipeline from ingest")

    def _check(self, length: int, what: str) -> None:
        """Refuse to permute something that is not this corpus.

        A length disagreement means the table the identifiers came from and the
        thing being permuted describe different corpora.  Saying so beats an
        IndexError, and beats silently falling back to row order.  Every
        operation goes through this, so none of them can quietly disagree about
        which corpus is being permuted.
        """
        if self._order is not None and length != len(self._order):
            raise self._mismatch(length, what)

    def apply(self, matrix):
        """Rows of ``matrix`` in canonical order.  The original is untouched."""
        if self._order is None:
            return matrix
        self._check(len(matrix), "the array")
        return matrix[self._order]

    def reorder(self, items: Sequence):
        """``items`` (a list, not an array) in canonical order."""
        if self._order is None:
            return list(items)
        self._check(len(items), "the sequence")
        return [items[i] for i in self._order]

    def restore(self, values: Sequence) -> list:
        """Undo :meth:`apply` or :meth:`reorder` for a per-row result.

        Guarded like the rest: restoring a result of the wrong length would
        otherwise leave ``None`` holes to reach a CSV column, or raise a bare
        IndexError with nothing to say about why.
        """
        values = list(values)
        if self._order is None:
            return values
        self._check(len(values), "the result")
        restored: list = [None] * len(values)
        for position, row in enumerate(self._order):
            restored[row] = values[position]
        return restored

    def nodes(self, n_nodes: int):
        """Node ids in the order a graph should receive them."""
        if self._order is None:
            return range(n_nodes)
        self._check(n_nodes, "the graph")
        return self._order

    def rank(self, node: int) -> int:
        """Where ``node`` sits canonically — a deterministic sort key."""
        if self._rank is None:
            return node
        if not 0 <= node < len(self._rank):
            raise self._mismatch(node + 1, "a graph node id")
        return self._rank[node]
