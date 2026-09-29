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

Before any model loads
----------------------
  - `adapter_out_dir` must not resolve to `adapter_dir`, or training would
    overwrite the adapter the embedding step reads — refused.
  - The coupling matrix must pass the alignment guard against the corpus table
    (its build record names the `paper_id` of every row) — refused otherwise,
    naming the divergence.  Text *i* is then the title + abstract of the paper
    whose `paper_id` is record row *i*, taken from that same corpus table.
  - At least one pair must reach `min_coupling` — refused otherwise.

After training
--------------
  The adapter is written to the configuration's `adapter_out_dir`
  (default `{prefix}_adapter_new/`), with `training.json` beside it recording the
  resolved hyperparameters, the base model, the coupling matrix's digest and
  the pair count.  `embed_specter2.py --finetuned` reads
  `adapter_dir` (default `{prefix}_adapter/`) — a separate key, so training
  never overwrites the adapter the embedding step is currently using.  Point
  `adapter_dir` at the new directory once a run is worth embedding with.

Requirements (GPU machine)
--------------------------
  pip install torch transformers adapters sentence-transformers scipy pandas numpy tqdm

Usage
-----
  uv run python3 -m corpus_network.finetune_specter2
  uv run python3 -m corpus_network.finetune_specter2 --epochs 5 --lr 3e-5 --min-coupling 3
  uv run python3 -m corpus_network.finetune_specter2 --config other_corpus.toml
"""
import argparse
import json
import os
import random
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
from adapters import AutoAdapterModel, LoRAConfig
from tqdm import tqdm

from corpus_network import alignment
from corpus_network import corpus_config
from corpus_network import paper_identity

CFG = corpus_config.load_or_exit()

# ── Files (from the corpus configuration) ──────────────────────────────────
COUPLING_FILE  = CFG.artifact("coupling_npz")
# Texts come from the corpus table the coupling matrix was built from
# (paper_identity.corpus_rows), joined on paper_id through its build record.
OUTPUT_ADAPTER = CFG.artifact("adapter_out_dir")  # where to save adapter weights
# Deliberately not "adapter_dir": that is what embed_specter2.py --finetuned
# reads, and a training run must not overwrite the adapter in use.
ADAPTER_IN_USE = CFG.artifact("adapter_dir")
TRAINING_RECORD = "training.json"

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

def check_adapter_dirs(out_dir: str, in_use: str) -> None:
    """Refuse when training would write into the adapter embedding reads."""
    if os.path.realpath(out_dir) == os.path.realpath(in_use):
        corpus_config.fail(
            f"[artifacts].adapter_out_dir ({out_dir}) resolves to the same "
            f"directory as [artifacts].adapter_dir ({in_use}) — training would "
            "overwrite the adapter embed_specter2.py --finetuned reads. Point "
            "adapter_out_dir somewhere else.")


def coupling_preflight(cfg) -> tuple[list[dict], str, list[str]]:
    """Prove the coupling matrix against the corpus table, or refuse.

    Returns the corpus rows, their table, and the ``paper_id`` sequence the
    matrix's build record names — row *i* of the matrix is that paper.
    """
    ids, table, problems = alignment.corpus_ids(cfg)
    if problems:
        corpus_config.fail("the corpus table cannot vouch for the coupling "
                           "matrix — " + "; ".join(problems))
    key = alignment.COUPLING_ARTIFACT[0]
    check = alignment.check_artifact(cfg, key, f"[artifacts].{key}", ids)
    if check.status == alignment.NOT_BUILT:
        corpus_config.fail(f"no coupling matrix at {check.path} — run "
                           "fetch_references.py and compute_coupling.py first")
    divergences = [*check.problems,
                   *alignment.corpus_table_divergence(cfg, ids, table)]
    if check.failed or divergences:
        corpus_config.fail(
            f"coupling matrix {check.path} is not aligned with the corpus table "
            f"{table}: " + "; ".join(divergences)
            + " — rebuild it with compute_coupling.py before fine-tuning")
    record = alignment.read_build_record(check.record)
    rows = paper_identity.read_table(table)
    return rows, table, [str(pid).strip() for pid in record[alignment.IDS_KEY]]


def build_texts(rows: list[dict], paper_ids: list[str], sep: str) -> list[str]:
    """Title + ``sep`` + abstract for each paper, in ``paper_ids`` order.

    ``paper_ids`` is the coupling matrix's build record, so text *i* is the
    paper matrix row *i* holds — joined on identifier, never on position.
    """
    by_id = {str(row.get(paper_identity.ID_COLUMN) or "").strip(): row
             for row in rows}
    missing = [pid for pid in paper_ids if pid not in by_id]
    if missing:
        raise paper_identity.IdentityError(
            f"{len(missing)} paper(s) of the coupling matrix are not in the "
            f"corpus table: {', '.join(missing[:paper_identity.REPORT_LIMIT])}")
    return [(by_id[pid].get("title") or "") + sep + (by_id[pid].get("abstract") or "")
            for pid in paper_ids]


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


def require_pairs(pairs, min_coupling: int, coupling_npz: str) -> None:
    if pairs:
        return
    mat = sp.load_npz(coupling_npz)
    top = int(mat.max()) if mat.nnz else 0
    corpus_config.fail(
        f"no paper pair in {coupling_npz} shares at least {min_coupling} "
        f"references (the highest coupling is {top}), so there is nothing to "
        "train on — lower [spaces.finetuned].min_coupling or pass "
        "--min-coupling" + (f" {top}" if top else "")
        + ("" if top else "; the matrix is empty — check fetch_references.py's "
           "summary for failed fetches"))


@dataclass
class Plan:
    """Everything training needs that can be checked without a model."""
    rows: list[dict]
    table: str
    paper_ids: list[str]
    pairs: list[tuple[int, int]]
    # Digest of the coupling matrix as proved and read here, before training,
    # so training.json names the matrix trained on even if it is rebuilt meanwhile.
    coupling_sha256: str


def preflight(cfg, min_coupling: int) -> Plan:
    """Every refusal, in order, before any model or tokenizer is loaded."""
    check_adapter_dirs(cfg.artifact("adapter_out_dir"), cfg.artifact("adapter_dir"))
    rows, table, paper_ids = coupling_preflight(cfg)
    coupling_npz = cfg.artifact("coupling_npz")
    pairs = build_pairs(coupling_npz, min_coupling)
    require_pairs(pairs, min_coupling, coupling_npz)
    return Plan(rows, table, paper_ids, pairs, alignment.file_digest(coupling_npz))


def write_training_record(out_dir: str, plan: Plan, hyperparameters: dict) -> str:
    """``training.json``: what this adapter was trained from and how."""
    path = os.path.join(out_dir, TRAINING_RECORD)
    payload = {
        "base_model": BASE_MODEL,
        "proximity_adapter": PROXY_ADAPTER,
        "hyperparameters": hyperparameters,
        "coupling": {
            "path": COUPLING_FILE,
            "sha256": plan.coupling_sha256,
            "record": alignment.record_path(CFG, alignment.COUPLING_ARTIFACT[0]),
        },
        "corpus_table": plan.table,
        "papers": len(plan.paper_ids),
        "pairs": len(plan.pairs),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path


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
    # Every refusal comes before any model loads.
    plan = preflight(CFG, args.min_coupling)
    pairs = plan.pairs
    print(f"Coupling matrix {COUPLING_FILE} aligned with {plan.table} "
          f"({len(plan.paper_ids)} papers)")
    print(f"  {len(pairs)} positive pairs (min coupling={args.min_coupling})")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cpu":
        print("WARNING: running on CPU will be very slow. Use a GPU machine.")

    # ── Load tokenizer and build texts ──────────────────────────────────────
    print("Loading tokenizer…")
    try:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    except Exception as exc:                  # any failure is a stated refusal
        corpus_config.fail(corpus_config.model_load_failure(
            f"the base model {BASE_MODEL!r} ([spaces.semantic].base_model)", exc))
    texts = build_texts(plan.rows, plan.paper_ids, tokenizer.sep_token)
    print(f"  {len(texts)} paper texts built")

    dataset = CouplingPairDataset(texts, pairs)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                         collate_fn=collate_fn(tokenizer, MAX_LENGTH))

    # ── Load SPECTER2 + add LoRA adapter ─────────────────────────────────────
    print("Loading SPECTER2…")
    try:
        model = AutoAdapterModel.from_pretrained(BASE_MODEL)
    except Exception as exc:
        corpus_config.fail(corpus_config.model_load_failure(
            f"the base model {BASE_MODEL!r} ([spaces.semantic].base_model)", exc))
    try:
        model.load_adapter(PROXY_ADAPTER, source="hf",
                           load_as="specter2_proximity", set_active=True)
    except Exception as exc:
        corpus_config.fail(corpus_config.model_load_failure(
            f"the adapter {PROXY_ADAPTER!r} ([spaces.semantic].adapter)", exc))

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
    record = write_training_record(OUTPUT_ADAPTER, plan, {
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "min_coupling": args.min_coupling,
        "lora_rank": args.lora_rank,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "max_length": MAX_LENGTH,
        "pool": args.pool,
        "seed": SEED,
    })
    print(f"\nSaved LoRA adapter → {OUTPUT_ADAPTER}/")
    print(f"Written {record}")
    print("To embed with it, point [artifacts].adapter_dir at that directory, then:")
    print("  uv run python3 -m corpus_network.embed_specter2 --finetuned")


if __name__ == "__main__":
    main()
