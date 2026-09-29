"""
Rebuild every enabled representation array, and the coupling matrix, under the
alignment guard.

The guard (verify_alignment.py) refuses any array without a build record, and a
build record is only ever written by the run that writes its array.  This script
is how existing arrays are brought under the guard: it re-runs each enabled
space's writer, then the coupling matrix, then the guard itself.

Stages, in order (a disabled space is skipped entirely):

    semantic embeddings     embed_specter2.py
    fine-tuned embeddings   embed_specter2.py --finetuned   (needs adapter_dir)
    lexical embeddings      embed_tfidf.py
    coupling matrix         compute_coupling.py             (needs the reference
                                                             lists and the enriched
                                                             corpus table; no network)
    alignment guard         verify_alignment.py

Every stage's prerequisites are checked before the first stage starts, and so
is the corpus itself — a missing adapter or reference file, a corpus with no
usable identity, corpus tables that disagree, or an enriched table with no
OpenAlex ids is found before hours of embedding, not after.
The run stops at the first stage that fails; later stages, the guard included,
are not run.  Without CUDA it warns and carries on — the embedders fall back to
CPU, which is slow but correct.  On success it lists the downstream stages that
read the rebuilt arrays; it does not run them.

Usage:
    uv run python3 -m corpus_network.rebuild_spaces
    uv run python3 -m corpus_network.rebuild_spaces --config other_corpus.toml
"""
import argparse
import csv
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from corpus_network import alignment
from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()


@dataclass
class Stage:
    name: str
    script: str
    args: list[str] = field(default_factory=list)
    # (path, what it is) — each must exist before the rebuild starts.
    requires: list[tuple[str, str]] = field(default_factory=list)

    @property
    def command(self) -> str:
        return " ".join([self.script, *self.args])


# Per space: its writer, and what re-reads its array downstream.
SPACE_STAGES = {
    "semantic": ("semantic embeddings", "embed_specter2.py", []),
    "finetuned": ("fine-tuned embeddings", "embed_specter2.py", ["--finetuned"]),
    "lexical": ("lexical embeddings", "embed_tfidf.py", []),
}
DOWNSTREAM = {
    "semantic": ["cluster_papers.py --method embeddings",
                 "cluster_papers.py --method louvain_embeddings",
                 "topic_model.py"],
    "finetuned": ["cluster_papers.py --method embeddings_ft",
                  "cluster_papers.py --method louvain_embeddings_ft",
                  "topic_model.py --ft"],
    "lexical": ["cluster_papers.py --method tfidf",
                "cluster_papers.py --method louvain_tfidf",
                "topic_model.py --tfidf"],
}
EXPORTS = ["export_html.py", "export_paper_pages.py"]


def plan(cfg) -> list[Stage]:
    """The stages a rebuild runs for ``cfg``, in order."""
    stages = []
    for space in cfg.enabled_spaces:
        name, script, args = SPACE_STAGES[space]
        requires = []
        if space == "finetuned":
            requires.append((cfg.artifact("adapter_dir"),
                             "the fine-tuned adapter (adapter_dir)"))
        stages.append(Stage(name, script, list(args), requires))
    # Coupling takes its row order and OpenAlex ids from the corpus table, not
    # from anything clustering writes downstream.
    stages.append(Stage("coupling matrix", "compute_coupling.py", [], [
        (cfg.artifact("references"),
         "the reference lists (references; run fetch_references.py)"),
        (cfg.artifact("openalex"),
         "the OpenAlex-enriched corpus table (openalex; run find_openalex_ids.py)"),
    ]))
    stages.append(Stage("alignment guard", "verify_alignment.py"))
    return stages


def has_column(table: str, column: str) -> bool:
    """Is ``column`` in ``table``'s header?  Read without loading the table."""
    with open(table, newline="", encoding="utf-8-sig") as f:
        return column in next(csv.reader(f), [])


def corpus_preflight(cfg, stages: list[Stage]) -> list[str]:
    """What is wrong with the corpus itself, before any stage runs.

    Every stage reads the canonical corpus table and each refuses a corpus it
    cannot address by identifier — but only when its own turn comes, and the
    coupling stage's turn is after every embedding has been computed.  The
    guard's corpus checks are cheap and are exactly the ones those stages would
    make, so they run here instead of hours later.
    """
    ids, table, problems = alignment.corpus_ids(cfg)
    if problems:
        return problems
    problems = alignment.corpus_table_divergence(cfg, ids, table)
    if any(stage.script == "compute_coupling.py" for stage in stages) \
            and not has_column(table, "openalex_id"):
        problems.append(
            f"{table} has no 'openalex_id' column, so no paper can be matched "
            f"to its references — run find_openalex_ids.py first")
    return problems


def preflight(cfg, stages: list[Stage]) -> list[str]:
    """Everything that would stop the rebuild, found before any stage runs."""
    missing = [f"stage '{stage.name}' ({stage.command}) needs {what}, "
               f"not found at {path}"
               for stage in stages for path, what in stage.requires
               if not os.path.exists(path)]
    # A stage's inputs must exist before the corpus they describe is worth
    # reading, so a missing file is reported on its own.
    return missing or corpus_preflight(cfg, stages)


def downstream(cfg) -> list[str]:
    commands = [cmd for space in cfg.enabled_spaces for cmd in DOWNSTREAM[space]]
    return commands + EXPORTS


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def stop(stage: Stage, reason: str, skipped: list[Stage]) -> None:
    print(f"\nerror: rebuild stopped at stage '{stage.name}' ({stage.command}): "
          f"{reason}", file=sys.stderr)
    if skipped:
        print("  not run: " + ", ".join(f"'{s.name}'" for s in skipped),
              file=sys.stderr)
    raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    corpus_config.add_config_argument(parser)
    args = parser.parse_args()
    # Every child stage must resolve the same corpus this run did.
    config_args = ["--config", args.config] if args.config else []

    stages = plan(CFG)
    print(f"Rebuilding {CFG.name}: spaces {', '.join(CFG.enabled_spaces)}")
    for number, stage in enumerate(stages, 1):
        print(f"  {number}. {stage.name:<22} {stage.command}")
    print(flush=True)

    problems = preflight(CFG, stages)
    if problems:
        print("error: rebuild not started — problem(s) found before stage 1:",
              file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        raise SystemExit(2)

    if {"semantic", "finetuned"} & set(CFG.enabled_spaces) and not cuda_available():
        print("warning: no CUDA device available — the semantic embedders fall "
              "back to CPU, which is much slower. Continuing.",
              file=sys.stderr, flush=True)

    for number, stage in enumerate(stages):
        print(f"── stage {number + 1}/{len(stages)}: {stage.name} "
              f"({stage.command}) ──", flush=True)
        result = subprocess.run(
            [sys.executable, "-m", f"corpus_network.{Path(stage.script).stem}",
             *stage.args, *config_args])
        if result.returncode != 0:
            stop(stage, f"exited with status {result.returncode}",
                 stages[number + 1:])
        print(flush=True)

    suffix = f" --config {args.config}" if args.config else ""
    print("Rebuild complete and aligned. Re-run the downstream stages that read "
          "these arrays:")
    for command in downstream(CFG):
        script, _, rest = command.partition(" ")
        stage = f"corpus_network.{Path(script).stem}"
        print(f"  uv run python3 -m {stage}{' ' + rest if rest else ''}{suffix}")


if __name__ == "__main__":
    main()
