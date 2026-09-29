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

A model that cannot be loaded — offline (HF_HUB_OFFLINE=1) and not in the
local HuggingFace cache, above all — is refused naming the model and
HF_HUB_OFFLINE, before any array or index is written.  The script never sets
HF_HUB_OFFLINE itself, never retries and never falls back to another model.

Use --index-only to (re)write just the index CSV from the corpus table: it is a
projection of those rows, so no model is loaded, no GPU is needed and no array is
read or written. An index already on disk is verified row-for-row on title and
DOI first and the run stops on any mismatch, because the arrays beside it are
addressed by row order.

Usage:
    uv run python3 -m corpus_network.embed_specter2
    uv run python3 -m corpus_network.embed_specter2 --finetuned
    uv run python3 -m corpus_network.embed_specter2 --index-only
    uv run python3 -m corpus_network.embed_specter2 --config other_corpus.toml
"""
import argparse
import os

import numpy as np
from tqdm import tqdm

from corpus_network import alignment
from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

OUTPUT_NPY    = CFG.artifact("semantic_embeddings")
OUTPUT_NPY_FT = CFG.artifact("finetuned_embeddings")
OUTPUT_IDX    = CFG.artifact("index")
BATCH_SIZE    = int(CFG.get("spaces.semantic.batch_size", 16))
MAX_LENGTH    = int(CFG.get("spaces.semantic.max_length", 512))
BASE_MODEL    = str(CFG.get("spaces.semantic.base_model"))
ADAPTER       = str(CFG.get("spaces.semantic.adapter"))   # proximity adapter
FT_ADAPTER    = CFG.artifact("adapter_dir")  # fine-tuned LoRA adapter directory


def _load_base():
    """The base model and its tokenizer — the one place weights are fetched.

    The model libraries are imported here, not at module scope, so --index-only
    needs neither them nor a model download.
    """
    from transformers import AutoTokenizer
    from adapters import AutoAdapterModel
    return (AutoTokenizer.from_pretrained(BASE_MODEL),
            AutoAdapterModel.from_pretrained(BASE_MODEL))


def load_model(finetuned=False):
    """Load the model, or refuse naming it — before anything is written.

    A model that cannot be loaded (offline and not cached, above all) is a
    stated refusal naming the model and HF_HUB_OFFLINE; nothing else is tried.
    """
    if finetuned and not os.path.isdir(FT_ADAPTER):
        corpus_config.fail(
            f"no fine-tuned adapter at {FT_ADAPTER}/ ([artifacts].adapter_dir) — "
            "train one with finetune_specter2.py and point adapter_dir at it")
    try:
        tokenizer, model = _load_base()
    except Exception as exc:                  # any failure is a stated refusal
        corpus_config.fail(corpus_config.model_load_failure(
            f"the base model {BASE_MODEL!r} ([spaces.semantic].base_model)", exc))
    try:
        if finetuned:
            print(f"Loading fine-tuned SPECTER2 adapter from {FT_ADAPTER}/ ...")
            model.load_adapter(FT_ADAPTER, load_as="coupling_lora", set_active=True)
        else:
            print("Loading SPECTER2 model and proximity adapter...")
            model.load_adapter(ADAPTER, source="hf", load_as="specter2",
                               set_active=True)
    except Exception as exc:
        what = (f"the fine-tuned adapter {FT_ADAPTER}/ ([artifacts].adapter_dir, "
                "written by finetune_specter2.py)"
                if finetuned else
                f"the adapter {ADAPTER!r} ([spaces.semantic].adapter)")
        corpus_config.fail(corpus_config.model_load_failure(
            what, exc, local=finetuned))

    import torch
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"  Running on: {device}")
    return tokenizer, model, device


def load_rows():
    """The corpus table to embed — one rule, shared with embed_tfidf.py."""
    try:
        rows, path = paper_identity.corpus_rows(CFG)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))
    print(f"Loading entries from {path}...")
    print(f"  {len(rows)} entries loaded")
    return rows, path


def write_index(rows, *, verify):
    """Write the index CSV: row_index → paper_id → entry metadata.

    ``verify`` only on the --index-only path: there the array is left alone and
    so must stay aligned with the index being replaced. A full embed writes both
    from the same rows and cannot misalign them, so it must not refuse a corpus
    that has legitimately gained or lost a paper.
    """
    try:
        return paper_identity.build_index(OUTPUT_IDX, rows, verify=verify)
    except paper_identity.IdentityError as exc:
        corpus_config.fail(str(exc))


def encode_batch(texts, tokenizer, model, device):
    import torch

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
    parser.add_argument("--index-only", action="store_true",
                        help=f"rebuild {OUTPUT_IDX} from the corpus table and stop: "
                             "no model is loaded and no embedding array is read "
                             "or written")
    args = parser.parse_args()

    output_npy = OUTPUT_NPY_FT if args.finetuned else OUTPUT_NPY
    array_key = "finetuned_embeddings" if args.finetuned else "semantic_embeddings"

    CFG.ensure_output_dir()

    if args.index_only:
        # No array is written, so no build record is either.
        rows, _ = load_rows()
        rebuilt = write_index(rows, verify=True)
        print(f"Written {OUTPUT_IDX} — {len(rebuilt)} rows, "
              "no embedding array touched")
        return

    # The corpus first: a missing one is refused without touching a model.
    # Then the model — refused, naming it, before the index or array is written.
    rows, source = load_rows()
    tokenizer, model, device = load_model(finetuned=args.finetuned)

    # Build input texts: title + SEP + abstract
    texts = [
        (row.get("title") or "") + tokenizer.sep_token + (row.get("abstract") or "")
        for row in rows
    ]

    # Write index CSV
    write_index(rows, verify=False)

    # Encode in batches
    all_embeddings = []
    batches = [texts[i:i + BATCH_SIZE] for i in range(0, len(texts), BATCH_SIZE)]

    for batch in tqdm(batches, desc="Embedding", unit="batch"):
        emb = encode_batch(batch, tokenizer, model, device)
        all_embeddings.append(emb)

    embeddings = np.vstack(all_embeddings)
    # The old record goes before the array is replaced, and the new one is
    # written after it in this same run: a run that dies in between leaves an
    # unrecorded array, which the guard refuses, never a new array beside an
    # old record.
    alignment.discard_build_record(CFG, array_key)
    np.save(output_npy, embeddings)
    record = alignment.write_build_record(
        CFG, array_key,
        [row.get(paper_identity.ID_COLUMN) for row in rows], source=source)

    print(f"\nDone. Embeddings shape: {embeddings.shape}")
    print(f"  {output_npy}  — float32 array, one row per entry")
    print(f"  {OUTPUT_IDX} — index mapping row number to entry metadata")
    print(f"  {record} — build record: the {paper_identity.ID_COLUMN} sequence "
          "the array was built from")


if __name__ == "__main__":
    main()
