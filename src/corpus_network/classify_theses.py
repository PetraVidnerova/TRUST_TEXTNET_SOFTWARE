"""
Classify papers against the configured claims using zero-shot NLI.

Part of the optional annotation plugin (see annotation.py).  With
``[annotation].enabled = false`` — the default — this stage says so and exits 0
without loading a model or opening a file.

For each (abstract, claim) the model, ``[annotation].nli_model``, picks one of:
  supports   → the abstract argues for the claim
  opposes    → the abstract argues against it
  neutral    → the abstract does not clearly take a stance

One pick per claim, so a paper cannot support both a claim and its negation.

Output: the "annotations" artifact — the corpus table (paper_id included) plus,
per claim, ``<key>__stance`` (supports/opposes/neutral) and ``<key>__score``
(confidence 0–1).  The viewer, the paper pages, the timeline and stance
clustering read it back as the ``nli`` source, joined on paper_id.

Runs on CPU when no GPU is present, just more slowly.

Usage:
    uv run python3 -m corpus_network.classify_theses --config my_corpus.toml
    uv run python3 -m corpus_network.classify_theses --config my_corpus.toml --batch-size 4
"""
import argparse
import csv
import os

from corpus_network import annotation
from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()

KEYWORDS_FILE  = CFG.artifact("keywords")
CANONICAL_FILE = CFG.artifact("canonical")
OUTPUT_FILE    = CFG.artifact("annotations")
DEFAULT_BATCH  = 8


def load_pipeline(model: str):
    import torch
    from transformers import pipeline
    print(f"Loading {model}…")
    device = 0 if torch.cuda.is_available() else -1
    try:
        pipe = pipeline("zero-shot-classification", model=model, device=device)
    except Exception as exc:                  # any failure is a stated refusal
        corpus_config.fail(corpus_config.model_load_failure(
            f"the NLI model {model!r} ([annotation].nli_model)", exc))
    print(f"  Running on: {'GPU' if device == 0 else 'CPU'}")
    return pipe


def classify_batch(pipe, abstracts: list[str], claim: dict) -> list[dict]:
    """Classify a batch of abstracts against one claim → [{stance, score}]."""
    results = pipe(
        abstracts,
        candidate_labels=[
            f"supports the view that {claim['pro']}",
            f"opposes the view that {claim['pro']} and argues that {claim['con']}",
            f"does not take a clear stance on {claim['topic']}",
        ],
        hypothesis_template="This abstract {}",
        multi_label=False,
    )
    if isinstance(results, dict):
        results = [results]

    out = []
    for r in results:
        best = r["labels"][0]
        score = round(r["scores"][0], 4)
        if best.startswith("supports"):
            stance = "supports"
        elif best.startswith("opposes"):
            stance = "opposes"
        else:
            stance = "neutral"
        out.append({"stance": stance, "score": score})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH,
                        help=f"abstracts per NLI batch (default: {DEFAULT_BATCH})")
    args = parser.parse_args()

    if not annotation.enabled(CFG):
        print(f"classify_theses.py: {annotation.off_reason()}.")
        return

    from tqdm import tqdm

    claims = annotation.claims(CFG)
    path = KEYWORDS_FILE if os.path.exists(KEYWORDS_FILE) else CANONICAL_FILE
    if not os.path.exists(path):
        corpus_config.fail(f"neither {KEYWORDS_FILE} nor {CANONICAL_FILE} exists "
                           "— run the pipeline from ingest first")
    print(f"Loading entries from {path}…")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        corpus_config.fail(f"{path} holds no papers")
    if not all(str(r.get(annotation.ID_COLUMN) or "").strip() for r in rows):
        corpus_config.fail(
            f"{path} does not give every paper a {annotation.ID_COLUMN} — the "
            "stances could not be joined back to their papers; run "
            "migrate_identity.py")

    abstracts = [
        (row.get("abstract", "") or "").strip() or "No abstract available."
        for row in rows
    ]

    pipe = load_pipeline(str(CFG.get("annotation.nli_model")))

    results = {c["key"]: [None] * len(rows) for c in claims}
    for claim in claims:
        print(f"\nClaim {claim['key']}: {claim['topic']}")
        for i in tqdm(range(0, len(abstracts), args.batch_size), unit="batch"):
            batch = abstracts[i:i + args.batch_size]
            results[claim["key"]][i:i + len(batch)] = classify_batch(pipe, batch, claim)

    fieldnames = list(rows[0].keys())
    for claim in claims:
        fieldnames += [annotation.stance_column(claim["key"]),
                       annotation.score_column(claim["key"])]

    CFG.ensure_output_dir()
    tmp = OUTPUT_FILE + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, row in enumerate(rows):
            for claim in claims:
                r = results[claim["key"]][i] or {}
                row[annotation.stance_column(claim["key"])] = r.get("stance", "")
                row[annotation.score_column(claim["key"])] = r.get("score", "")
            writer.writerow(row)
    os.replace(tmp, OUTPUT_FILE)

    print(f"\nDone → {OUTPUT_FILE}")
    print(f"Columns: {len(claims)} claims × (stance + score)")


if __name__ == "__main__":
    main()
