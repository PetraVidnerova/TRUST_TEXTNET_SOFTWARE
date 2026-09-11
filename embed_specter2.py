"""
Generate SPECTER2 embeddings for the configured corpus.
Input:  title + abstract per row of the enriched corpus CSV (falling back to the
        canonical CSV when the OpenAlex enrichment has not been run)
Output: embeddings saved as .npy (shape: N x 768) + index CSV mapping row → entry

Use --finetuned to embed with the fine-tuned LoRA adapter (finetune_specter2.py
output) instead of the stock proximity adapter. Fine-tuned embeddings are written
to the configured "finetuned_embeddings" artifact, the file the clustering and
topic steps expect. The adapter directory is a single configuration key, shared
with finetune_specter2.py, so the writer and reader cannot disagree about it.

Usage:
    uv run python3 embed_specter2.py
    uv run python3 embed_specter2.py --finetuned
    uv run python3 embed_specter2.py --config other_corpus.toml
"""
import argparse
import csv
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

import corpus_config

CFG = corpus_config.load_or_exit()

INPUT         = CFG.artifact("openalex")   # falls back to the canonical CSV
FALLBACK      = CFG.artifact("canonical")
OUTPUT_NPY    = CFG.artifact("semantic_embeddings")
OUTPUT_NPY_FT = CFG.artifact("finetuned_embeddings")
OUTPUT_IDX    = CFG.artifact("index")
BATCH_SIZE    = int(CFG.get("spaces.semantic.batch_size", 16))
MAX_LENGTH    = int(CFG.get("spaces.semantic.max_length", 512))
BASE_MODEL    = str(CFG.get("spaces.semantic.base_model"))
ADAPTER       = str(CFG.get("spaces.semantic.adapter"))   # proximity adapter
FT_ADAPTER    = CFG.artifact("adapter_dir")  # fine-tuned LoRA adapter directory


def load_model(finetuned=False):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    if finetuned:
        print(f"Loading fine-tuned SPECTER2 adapter from {FT_ADAPTER}/ ...")
        model.load_adapter(FT_ADAPTER, load_as="coupling_lora", set_active=True)
    else:
        print("Loading SPECTER2 model and proximity adapter...")
        model.load_adapter(ADAPTER, source="hf", load_as="specter2", set_active=True)
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  Running on: {device}")
    return tokenizer, model, device


def load_rows():
    import os
    path = INPUT if os.path.exists(INPUT) else FALLBACK
    print(f"Loading entries from {path}...")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"  {len(rows)} entries loaded")
    return rows


def encode_batch(texts, tokenizer, model, device):
    inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        return_tensors="pt",
        return_token_type_ids=False,
        max_length=MAX_LENGTH,
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model(**inputs)
    # CLS token embedding
    return output.last_hidden_state[:, 0, :].cpu().float().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--finetuned", action="store_true",
                        help=f"embed with the fine-tuned LoRA adapter in {FT_ADAPTER}/ "
                             f"and write to {OUTPUT_NPY_FT}")
    args = parser.parse_args()

    output_npy = OUTPUT_NPY_FT if args.finetuned else OUTPUT_NPY

    CFG.ensure_output_dir()
    tokenizer, model, device = load_model(finetuned=args.finetuned)
    rows = load_rows()

    # Build input texts: title + SEP + abstract
    texts = [
        (row.get("title") or "") + tokenizer.sep_token + (row.get("abstract") or "")
        for row in rows
    ]

    # Write index CSV
    index_fields = ["row_index", "authors", "year", "title", "doi", "openalex_id"]
    with open(OUTPUT_IDX, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=index_fields, extrasaction="ignore")
        writer.writeheader()
        for i, row in enumerate(rows):
            writer.writerow({"row_index": i, **row})

    # Encode in batches
    all_embeddings = []
    batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]

    for batch in tqdm(batches, desc="Embedding", unit="batch"):
        emb = encode_batch(batch, tokenizer, model, device)
        all_embeddings.append(emb)

    embeddings = np.vstack(all_embeddings)
    np.save(output_npy, embeddings)

    print(f"\nDone. Embeddings shape: {embeddings.shape}")
    print(f"  {output_npy}  — float32 array, one row per entry")
    print(f"  {OUTPUT_IDX} — index mapping row number to entry metadata")


if __name__ == "__main__":
    main()
