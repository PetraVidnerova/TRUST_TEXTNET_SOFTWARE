"""
Extract keyphrases from abstracts using a token-classification model
(default: ml6team/keyphrase-extraction-kbir-inspec, trained on scientific
abstracts).  The model, batch size and confidence floor come from
[keyphrases] in the corpus configuration.

Output: the configured "keywords" artifact — the input CSV plus a 'keywords'
column (semicolon-separated).

A missing or empty corpus table, or a model that cannot be loaded (offline
and not cached, say), is a stated refusal before anything is written.

Usage:
    uv run python3 -m corpus_network.extract_keywords
    uv run python3 -m corpus_network.extract_keywords --config other_corpus.toml
"""
import argparse
import csv
import torch
from tqdm import tqdm
from transformers import pipeline

from corpus_network import corpus_config

CFG = corpus_config.load_or_exit()

INPUT     = CFG.artifact("openalex")    # falls back to the canonical CSV
FALLBACK  = CFG.artifact("canonical")
OUTPUT    = CFG.artifact("keywords")
MODEL     = str(CFG.get("keyphrases.model"))
BATCH     = int(CFG.get("keyphrases.batch_size", 16))
MIN_SCORE = float(CFG.get("keyphrases.min_score", 0.5))


def load_pipeline():
    """The keyphrase model, or a stated refusal naming it and HF_HUB_OFFLINE."""
    print(f"Loading model {MODEL}…")
    device = 0 if torch.cuda.is_available() else -1
    try:
        pipe = pipeline(
            "token-classification",
            model=MODEL,
            aggregation_strategy="simple",
            device=device,
        )
    except Exception as exc:                  # any failure is a stated refusal
        corpus_config.fail(corpus_config.model_load_failure(
            f"the keyphrase model {MODEL!r} ([keyphrases].model)", exc))
    print(f"  Running on: {'GPU' if device == 0 else 'CPU'}")
    return pipe


def extract_keywords(pipe, text: str) -> list[str]:
    if not text.strip():
        return []
    results = pipe(text)
    # Deduplicate, lowercase, filter low-confidence spans
    seen = set()
    keywords = []
    for r in results:
        kw = r["word"].strip().lower()
        if kw and r["score"] >= MIN_SCORE and kw not in seen:
            seen.add(kw)
            keywords.append(kw)
    return keywords


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.parse_args()

    path = INPUT if os.path.exists(INPUT) else FALLBACK
    if not os.path.exists(path):
        corpus_config.fail(f"no corpus table to extract keyphrases from: neither "
                           f"{INPUT} nor {FALLBACK} exists — run csv2csv.py first")
    print(f"Loading entries from {path}…")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        corpus_config.fail(f"{path} holds no papers — nothing to extract "
                           "keyphrases from; re-run csv2csv.py on a non-empty "
                           "source export")

    pipe = load_pipeline()

    # Process in batches for speed
    abstracts = [row.get("abstract", "") or "" for row in rows]
    all_keywords = [""] * len(rows)

    print(f"Extracting keywords from {len(rows)} abstracts…")
    for i in tqdm(range(0, len(abstracts), BATCH), unit="batch"):
        batch = abstracts[i:i + BATCH]
        # Skip empty abstracts
        results = []
        for text in batch:
            kws = extract_keywords(pipe, text)
            results.append("; ".join(kws))
        all_keywords[i:i + len(batch)] = results

    # Write output
    CFG.ensure_output_dir()
    fieldnames = list(rows[0].keys()) + ["keywords"]
    with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row, kws in zip(rows, all_keywords):
            row["keywords"] = kws
            writer.writerow(row)

    n_with_kws = sum(1 for k in all_keywords if k)
    print(f"\nDone. Keywords extracted for {n_with_kws}/{len(rows)} entries.")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
