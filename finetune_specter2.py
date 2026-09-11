"""
Fine-tune SPECTER2 on the configured corpus using bibliographic coupling
as the training signal (papers sharing many references → should embed close).

Method
------
  - Loads the pre-trained SPECTER2 proximity adapter
  - Adds a LoRA adapter on top (trains only ~2M parameters instead of 110M)
  - Trains with MultipleNegativesRankingLoss (in-batch negatives — efficient
    for small datasets, no need to mine hard negatives explicitly)
  - Positive pairs: paper pairs with bibliographic coupling score >= min-coupling
  - Saves the LoRA adapter weights (small file, ~few MB)

After training
--------------
  The adapter is written to the configuration's `adapter_out_dir`
  (default `specter2_finetuned/`).  `embed_specter2.py --finetuned` reads
  `adapter_dir` (default `finnedtuned_model/`) — a separate key, so training
  never overwrites the adapter the embedding step is currently using.  Point
  `adapter_dir` at the new directory once a run is worth embedding with.

Requirements (GPU machine)
--------------------------
  pip install torch transformers adapters sentence-transformers scipy pandas numpy tqdm

Usage
-----
  python finetune_specter2.py
  python finetune_specter2.py --epochs 5 --lr 3e-5 --min-coupling 3
  python finetune_specter2.py --config other_corpus.toml
"""
import argparse
import random
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from adapters import AutoAdapterModel, LoRAConfig
from tqdm import tqdm

import corpus_config

CFG = corpus_config.load_or_exit()

# ── Files (from the corpus configuration) ──────────────────────────────────
COUPLING_FILE  = CFG.artifact("coupling_npz")
PAPERS_FILE    = CFG.artifact("clusters")      # has title + abstract columns
THESES_FILE    = CFG.artifact("annotations")   # fallback for abstract column
CANONICAL_FILE = CFG.artifact("canonical")     # second fallback for abstracts
OUTPUT_ADAPTER = CFG.artifact("adapter_out_dir")  # where to save adapter weights
# Deliberately not "adapter_dir": that is what embed_specter2.py --finetuned
# reads, and a training run must not overwrite the adapter in use.

# ── Defaults (from [spaces.semantic] / [spaces.finetuned]) ─────────────────
BASE_MODEL     = str(CFG.get("spaces.semantic.base_model"))
PROXY_ADAPTER  = str(CFG.get("spaces.semantic.adapter"))   # proximity adapter
LORA_RANK      = int(CFG.get("spaces.finetuned.lora_rank", 16))
LORA_ALPHA     = int(CFG.get("spaces.finetuned.lora_alpha", 32))
LORA_DROPOUT   = float(CFG.get("spaces.finetuned.lora_dropout", 0.1))
MAX_LENGTH     = int(CFG.get("spaces.finetuned.max_length", 512))
BATCH_SIZE     = int(CFG.get("spaces.finetuned.batch_size", 16))
# minimum shared references to count as a positive pair
MIN_COUPLING   = int(CFG.get("spaces.finetuned.min_coupling", 2))
EPOCHS         = int(CFG.get("spaces.finetuned.epochs", 3))
LEARNING_RATE  = float(CFG.get("spaces.finetuned.learning_rate", 2e-5))
POOL           = str(CFG.get("spaces.finetuned.pool", "cls"))
SEED           = int(CFG.get("spaces.finetuned.seed", 42))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Dataset ──────────────────────────────────────────────────────────────────

class CouplingPairDataset(Dataset):
    """Each item is a (anchor_text, positive_text) pair.
    Negatives are handled in-batch by MultipleNegativesRankingLoss."""

    def __init__(self, texts: list[str], pairs: list[tuple[int, int]]):
        self.texts = texts
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        return self.texts[i], self.texts[j]


def collate_fn(tokenizer, max_length):
    def _collate(batch):
        anchors, positives = zip(*batch)
        enc_a = tokenizer(list(anchors),   padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt",
                          return_token_type_ids=False)
        enc_p = tokenizer(list(positives), padding=True, truncation=True,
                          max_length=max_length, return_tensors="pt",
                          return_token_type_ids=False)
        return enc_a, enc_p
    return _collate


# ── Loss ─────────────────────────────────────────────────────────────────────

def multiple_negatives_ranking_loss(emb_a: torch.Tensor,
                                    emb_p: torch.Tensor,
                                    scale: float = 20.0) -> torch.Tensor:
    """
    Each anchor is matched to its positive; all other positives in the batch
    serve as negatives.  Equivalent to cross-entropy over cosine similarity.
    scale = temperature^-1 (20 is a common default).
    """
    emb_a = F.normalize(emb_a, dim=-1)
    emb_p = F.normalize(emb_p, dim=-1)
    scores = torch.mm(emb_a, emb_p.T) * scale          # (B, B)
    labels = torch.arange(len(emb_a), device=emb_a.device)
    return F.cross_entropy(scores, labels)


# ── Model helpers ─────────────────────────────────────────────────────────────

def mean_pool(last_hidden_state: torch.Tensor,
              attention_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean pooling (CLS token is fine too; mean pool is slightly better)."""
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def encode(model, batch: dict, pool: str = "cls") -> torch.Tensor:
    out = model(**batch)
    if pool == "cls":
        return out.last_hidden_state[:, 0, :]
    return mean_pool(out.last_hidden_state, batch["attention_mask"])


# ── Main ──────────────────────────────────────────────────────────────────────

def build_texts(papers_file, theses_file, tokenizer):
    """Build title + SEP + abstract strings for every paper in the corpus."""
    import os
    df = pd.read_csv(papers_file).fillna("")
    if "abstract" not in df.columns:
        # The clusters file carries no abstract column; take it from whichever
        # upstream artifact is present, in the same row order.
        fallback = theses_file if os.path.exists(theses_file) else CANONICAL_FILE
        df2 = pd.read_csv(fallback).fillna("")
        df["abstract"] = df2["abstract"].values
    sep = tokenizer.sep_token
    return [
        (row["title"] or "") + sep + (row.get("abstract") or "")
        for _, row in df.iterrows()
    ]


def build_pairs(coupling_npz, min_coupling):
    mat = sp.load_npz(coupling_npz).tocoo()
    pairs = [(int(i), int(j), int(v))
             for i, j, v in zip(mat.row, mat.col, mat.data)
             if i < j and v >= min_coupling]
    # Shuffle and deduplicate (COO may have duplicates)
    seen = set()
    filtered = []
    for i, j, v in pairs:
        key = (i, j)
        if key not in seen:
            seen.add(key)
            filtered.append((i, j))
    random.shuffle(filtered)
    return filtered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    corpus_config.add_config_argument(parser)
    parser.add_argument("--epochs",       type=int,   default=EPOCHS)
    parser.add_argument("--lr",           type=float, default=LEARNING_RATE)
    parser.add_argument("--batch-size",   type=int,   default=BATCH_SIZE)
    parser.add_argument("--min-coupling", type=int,   default=MIN_COUPLING)
    parser.add_argument("--lora-rank",    type=int,   default=LORA_RANK)
    parser.add_argument("--pool",         choices=["cls", "mean"], default=POOL)
    args = parser.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: running on CPU will be very slow. Use a GPU machine.")

    # ── Load tokenizer and build texts ──────────────────────────────────────
    print("Loading tokenizer…")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    texts = build_texts(PAPERS_FILE, THESES_FILE, tokenizer)
    print(f"  {len(texts)} paper texts built")

    # ── Build training pairs ─────────────────────────────────────────────────
    pairs = build_pairs(COUPLING_FILE, args.min_coupling)
    print(f"  {len(pairs)} positive pairs (min coupling={args.min_coupling})")

    dataset = CouplingPairDataset(texts, pairs)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         collate_fn=collate_fn(tokenizer, MAX_LENGTH))

    # ── Load SPECTER2 + add LoRA adapter ─────────────────────────────────────
    print("Loading SPECTER2…")
    model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    model.load_adapter(PROXY_ADAPTER, source="hf",
                       load_as="specter2_proximity", set_active=True)

    lora_cfg = LoRAConfig(
        r=args.lora_rank,
        alpha=LORA_ALPHA,
        dropout=LORA_DROPOUT,
        use_gating=False,
    )
    model.add_adapter("coupling_lora", config=lora_cfg)
    model.train_adapter("coupling_lora")   # freeze everything except LoRA
    model.to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total:,} "
          f"({100*trainable/total:.2f}%)")

    # ── Optimiser + scheduler ─────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01,
    )
    total_steps   = len(loader) * args.epochs
    warmup_steps  = total_steps // 10
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\nTraining for {args.epochs} epochs…")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        bar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")
        for enc_a, enc_p in bar:
            enc_a = {k: v.to(device) for k, v in enc_a.items()}
            enc_p = {k: v.to(device) for k, v in enc_p.items()}

            emb_a = encode(model, enc_a, args.pool)
            emb_p = encode(model, enc_p, args.pool)
            loss  = multiple_negatives_ranking_loss(emb_a, emb_p)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            bar.set_postfix(loss=f"{loss.item():.4f}")

        avg = total_loss / len(loader)
        print(f"  Epoch {epoch} — avg loss: {avg:.4f}")

    # ── Save adapter ──────────────────────────────────────────────────────────
    CFG.ensure_output_dir()
    model.save_adapter(OUTPUT_ADAPTER, "coupling_lora")
    print(f"\nSaved LoRA adapter → {OUTPUT_ADAPTER}/")
    print("To embed with it, point [artifacts].adapter_dir at that directory, then:")
    print("  uv run python3 embed_specter2.py --finetuned")


if __name__ == "__main__":
    main()
