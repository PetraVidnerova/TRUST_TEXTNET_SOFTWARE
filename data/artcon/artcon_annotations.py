"""
ARTCON-local adapter: convert the three LLM classification files into the
framework's documented annotation schema (see annotation.py).

This is corpus code, not framework code.  ARTCON's LLM runs left three files in
two shapes the framework does not read:

* ``claude_classifications.json`` and ``gemini_classifications.json`` — one JSON
  array, one record per paper and thesis::

      {"paper_key": "…", "thesis_id": 1, "classification": "positive",
       "reason": "…", "thesis_positive": "…", "thesis_negative": "…"}

* ``fable_results.jsonl`` (or, failing that, ``claude_results.jsonl``) — one
  line per paper::

      {"paper": 0, "id": "…", "theses": {"1": {"output": "negative",
                                               "justification": "…"}, …}}

Both number their theses positionally: ``thesis_id`` N is the Nth claim of
ARTCON's claim set.  That positional join lives here and nowhere else — it is
mapped once, against the claim list in ``artcon.toml``.  For the JSON arrays it
is also checked against the thesis text each record carries, so there a
reordered claim list is refused rather than silently relabelled.  The per-paper
JSONL file carries no thesis text, so its mapping cannot be checked and is
trusted positionally: reorder the claims in ``artcon.toml`` and that source is
relabelled without warning.  ``positive`` / ``negative`` become
``supports`` / ``opposes``.

The output is one documented-schema JSONL file per source, at the path
``artcon.toml`` gives that source.  The input files are only ever read.

The LLM files are read from, and the JSONL files written to, ARTCON's corpus
directory ``data/artcon/`` (paths resolve against the configuration file).

Usage:
    uv run python3 data/artcon/artcon_annotations.py         # uses data/artcon/artcon.toml
    uv run python3 data/artcon/artcon_annotations.py --config data/artcon/artcon.toml
"""
import argparse
import json
import os
import sys
from pathlib import Path

from corpus_network import annotation
from corpus_network import corpus_config

# Beside this script, so the bare command works from any working directory.
DEFAULT_CONFIG = str(Path(__file__).resolve().parent / "artcon.toml")

# source name in artcon.toml → (shape, candidate input files; first present wins)
INPUTS = {
    "claude": ("array", ["claude_classifications.json"]),
    "gemini": ("array", ["gemini_classifications.json"]),
    "fable":  ("per-paper", ["fable_results.jsonl", "claude_results.jsonl"]),
}

STANCE_OF = {"positive": "supports", "negative": "opposes", "neutral": "neutral"}


class AdapterError(Exception):
    pass


def claim_for(thesis_id, claims: list[dict]) -> dict:
    try:
        n = int(thesis_id)
    except (TypeError, ValueError):
        raise AdapterError(f"thesis_id {thesis_id!r} is not a number")
    if not 1 <= n <= len(claims):
        raise AdapterError(f"thesis_id {n} is outside 1–{len(claims)}")
    return claims[n - 1]


def read_array(path: str, claims: list[dict], problems: list):
    """Yield (paper_id, claim_key, stance, reason) from a JSON-array file."""
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    for n, rec in enumerate(records):
        claim = claim_for(rec.get("thesis_id"), claims)
        # The positional mapping is only trusted when the text agrees.
        for field, key in (("thesis_positive", "pro"), ("thesis_negative", "con")):
            if field in rec and str(rec[field]).strip() != claim[key]:
                raise AdapterError(
                    f"{path} record {n}: thesis_id {rec.get('thesis_id')} reads "
                    f"{rec[field]!r} but claim {claim['key']!r} is "
                    f"{claim[key]!r} — the claim order in the configuration does "
                    "not match the one the file was produced with")
        stance = STANCE_OF.get(str(rec.get("classification") or "").strip())
        if stance is None:
            problems.append(f"record {n}: classification "
                            f"{rec.get('classification')!r} not recognised")
            continue
        yield (str(rec.get("paper_key") or "").strip(), claim["key"], stance,
               str(rec.get("reason") or ""))


def read_per_paper(path: str, claims: list[dict], problems: list):
    """Yield (paper_id, claim_key, stance, reason) from a per-paper JSONL file."""
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {line_no}: not valid JSON ({exc.msg})")
                continue
            paper_id = str(rec.get("id") or rec.get("paper_key") or "").strip()
            for tid, val in (rec.get("theses") or {}).items():
                output = val.get("output") if isinstance(val, dict) else val
                if not output:
                    continue
                stance = STANCE_OF.get(str(output).strip())
                if stance is None:
                    problems.append(f"line {line_no}: thesis {tid} output "
                                    f"{output!r} not recognised")
                    continue
                reason = val.get("justification", "") if isinstance(val, dict) else ""
                yield (paper_id, claim_for(tid, claims)["key"], stance,
                       str(reason or ""))


def convert(cfg, printer=print) -> list[str]:
    """Write every source this adapter knows about; return the paths written."""
    if not annotation.enabled(cfg):
        raise AdapterError("the configuration does not enable [annotation] — "
                           f"use {DEFAULT_CONFIG}")
    claims = annotation.claims(cfg)
    targets = {s["name"]: s["path"] for s in annotation.source_specs(cfg)
               if s["kind"] == "jsonl"}
    written = []
    for name, (shape, candidates) in INPUTS.items():
        if name not in targets:
            printer(f"  {name}: not a source in the configuration — skipped")
            continue
        found = [cfg.input_path(c) for c in candidates
                 if os.path.exists(cfg.input_path(c))]
        if not found:
            printer(f"  {name}: none of {', '.join(candidates)} present — skipped")
            continue
        source_path, target = found[0], targets[name]
        if os.path.abspath(source_path) == os.path.abspath(target):
            raise AdapterError(f"{name}: output {target} would overwrite its input")
        problems: list[str] = []
        reader = read_array if shape == "array" else read_per_paper
        tmp = target + ".tmp"
        n = 0
        with open(tmp, "w", encoding="utf-8") as out:
            for paper_id, claim, stance, reason in reader(source_path, claims, problems):
                record = {"paper_id": paper_id, "claim": claim, "stance": stance}
                if reason:
                    record["reason"] = reason
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
        os.replace(tmp, target)
        written.append(target)
        printer(f"  {name}: {n} record(s) {source_path} → {target}")
        for problem in problems:
            printer(f"    skipped {problem}")
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", metavar="PATH", default=DEFAULT_CONFIG,
                        help=f"ARTCON's configuration (default: {DEFAULT_CONFIG})")
    args = parser.parse_args()
    try:
        cfg = corpus_config.load_config(args.config)
        print(f"Converting ARTCON's LLM classifications ({args.config})…")
        convert(cfg)
    except (corpus_config.ConfigError, AdapterError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
