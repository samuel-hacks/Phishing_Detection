"""
FINE-TUNE DINOv2  —  standalone, nothing else
Fine-tunes the last 2 transformer blocks of facebook/dinov2-base on
Phishpedia screenshots for binary phishing/benign classification.

Saves fine-tuned backbone weights to visual_exp3_finetuned_model.pt

RUN
---
  nohup python3 finetune_dinov2_only.py > finetune_log.txt 2>&1 &
  tail -f finetune_log.txt

TIME ESTIMATE: ~12-15 hours on M5 MPS for 3 epochs on 58,992 images
"""

import warnings, logging, os
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

# MPS backward-pass instability fix — must be set before torch is imported
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import random, time
from pathlib import Path
from typing import List, Tuple
from PIL import Image

# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT   = Path(__file__).parent
PHISH_DIR   = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR  = REPO_ROOT / "benign_sample_30k"
MODEL_PATH  = REPO_ROOT / "visual_exp3_finetuned_model.pt"
DINOV2_MODEL = "facebook/dinov2-base"

# ── TUNE THESE ────────────────────────────────────────────────────────────────
FINETUNE_EPOCHS = 3
FINETUNE_BATCH  = 16    # reduced for MPS stability
RANDOM_SEED     = 42

random.seed(RANDOM_SEED)


def hdr(t):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# COLLECT PATHS
# ═════════════════════════════════════════════════════════════════════════════

def collect_paths() -> Tuple[List[Path], List[Path]]:
    hdr("COLLECTING DATASET PATHS")

    def gather(base: Path) -> List[Path]:
        shots = []
        for folder in base.iterdir():
            if folder.is_dir():
                shot = folder / "shot.png"
                if shot.exists():
                    shots.append(shot)
        return shots

    random.seed(RANDOM_SEED)
    phish  = gather(PHISH_DIR);  random.shuffle(phish)
    benign = gather(BENIGN_DIR); random.shuffle(benign)
    n = min(len(phish), len(benign))
    phish  = phish[:n]
    benign = benign[:n]

    print(f"\n  Phishing : {len(phish):,}")
    print(f"  Benign   : {len(benign):,}")
    print(f"  Total    : {len(phish)+len(benign):,}")

    return phish, benign


# ═════════════════════════════════════════════════════════════════════════════
# DATASET
# ═════════════════════════════════════════════════════════════════════════════

# Some Phishpedia benign screenshots are full-page scrolling captures
# with 100M+ pixels (very long pages). Loading these at full resolution
# before resize can crash the C-level image decode/resize pipeline.
# Fix: downsize any image with more than MAX_PIXELS pixels using PIL's
# own thumbnail (fast, memory-safe) BEFORE handing it to the processor.
MAX_PIXELS = 4_000_000   # ~2000x2000 — far more than DINOv2 needs (224x224)
Image.MAX_IMAGE_PIXELS = None  # disable PIL's decompression-bomb guard;
                                # we handle oversized images ourselves below

class PhishingDataset:
    def __init__(self, paths, labels, processor):
        self.paths, self.labels, self.processor = paths, labels, processor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        import torch
        try:
            img = Image.open(self.paths[idx])
            img = img.convert("RGB")

            # downsize huge screenshots BEFORE processor touches them
            w, h = img.size
            if w * h > MAX_PIXELS:
                scale = (MAX_PIXELS / (w * h)) ** 0.5
                new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
                img = img.resize((new_w, new_h), Image.BILINEAR)

            inputs = self.processor(images=img, return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)
        except Exception as e:
            pixel_values = torch.zeros(3, 224, 224)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return pixel_values, label


# ═════════════════════════════════════════════════════════════════════════════
# FINE-TUNE
# ═════════════════════════════════════════════════════════════════════════════

def finetune_dinov2(phish_paths, benign_paths):
    hdr("FINE-TUNING DINOv2  (last 2 transformer blocks)")

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from transformers import AutoImageProcessor, AutoModel

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device : {device}")

    step(f"Loading {DINOV2_MODEL}...")
    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL)
    backbone  = AutoModel.from_pretrained(DINOV2_MODEL)

    for param in backbone.parameters():
        param.requires_grad = False
    for block_idx in [10, 11]:
        for param in backbone.encoder.layer[block_idx].parameters():
            param.requires_grad = True
    for param in backbone.layernorm.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in backbone.parameters())
    print(f"  Trainable params: {trainable:,} / {total:,}  ({trainable/total*100:.1f}%)")

    head = nn.Linear(768, 1)
    backbone = backbone.to(device)
    head     = head.to(device)

    all_paths  = phish_paths + benign_paths
    all_labels = [1]*len(phish_paths) + [0]*len(benign_paths)

    n_val   = int(0.10 * len(all_paths))
    n_train = len(all_paths) - n_val
    indices = list(range(len(all_paths)))
    random.shuffle(indices)
    train_idx = indices[:n_train]
    val_idx   = indices[n_train:]

    train_paths  = [all_paths[i]  for i in train_idx]
    train_labels = [all_labels[i] for i in train_idx]
    val_paths    = [all_paths[i]  for i in val_idx]
    val_labels   = [all_labels[i] for i in val_idx]

    train_ds = PhishingDataset(train_paths, train_labels, processor)
    val_ds   = PhishingDataset(val_paths,   val_labels,   processor)

    train_loader = DataLoader(train_ds, batch_size=FINETUNE_BATCH,
                              shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=FINETUNE_BATCH,
                              shuffle=False, num_workers=0)

    print(f"\n  Train batches : {len(train_loader)}  ({n_train:,} images)")
    print(f"  Val batches   : {len(val_loader)}  ({n_val:,} images)")

    optimizer = torch.optim.AdamW([
        {"params": [p for p in backbone.parameters() if p.requires_grad],
         "lr": 1e-5, "weight_decay": 0.01},
        {"params": head.parameters(), "lr": 1e-4, "weight_decay": 0.01},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=FINETUNE_EPOCHS * len(train_loader)
    )
    criterion = nn.BCEWithLogitsLoss()

    step(f"Fine-tuning for {FINETUNE_EPOCHS} epoch(s)...")
    print(f"  Estimated time: ~{FINETUNE_EPOCHS*4:.0f}-{FINETUNE_EPOCHS*5:.0f} hours on M5 MPS")
    print()

    best_val_acc = 0.0
    history = []

    for epoch in range(1, FINETUNE_EPOCHS + 1):
        backbone.train(); head.train()
        train_loss = 0.0
        train_correct = 0
        t_epoch = time.time()

        for batch_idx, (pixels, labels) in enumerate(train_loader):
            pixels = pixels.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()

            try:
                outputs = backbone(pixel_values=pixels)
                cls_tok = outputs.last_hidden_state[:, 0, :]
                logits  = head(cls_tok).squeeze(-1)
                loss    = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()

            except RuntimeError as e:
                print(f"\n  [MPS error batch {batch_idx}, retrying on CPU: {e}]")
                optimizer.zero_grad()
                pixels_cpu = pixels.cpu()
                labels_cpu = labels.cpu()
                backbone.to("cpu"); head.to("cpu")
                outputs = backbone(pixel_values=pixels_cpu)
                cls_tok = outputs.last_hidden_state[:, 0, :]
                logits  = head(cls_tok).squeeze(-1)
                loss    = criterion(logits, labels_cpu)
                loss.backward()
                optimizer.step()
                scheduler.step()
                backbone.to(device); head.to(device)

            train_loss    += loss.item()
            preds          = (torch.sigmoid(logits) > 0.5).float().to(device)
            train_correct += (preds == labels).sum().item()

            if (batch_idx + 1) % 50 == 0:
                elapsed = time.time() - t_epoch
                pct     = (batch_idx+1) / len(train_loader) * 100
                eta     = elapsed / (batch_idx+1) * (len(train_loader)-batch_idx-1)
                print(f"  Epoch {epoch}/{FINETUNE_EPOCHS}  "
                      f"batch [{batch_idx+1:>4}/{len(train_loader)}  {pct:5.1f}%]  "
                      f"loss={train_loss/(batch_idx+1):.4f}  ETA {eta/60:.0f}min",
                      end="\r")

            if device.type == "mps" and (batch_idx+1) % 100 == 0:
                torch.mps.empty_cache()

        train_acc = train_correct / n_train
        mean_loss = train_loss / len(train_loader)

        backbone.eval(); head.eval()
        val_correct = 0
        val_loss    = 0.0
        with torch.no_grad():
            for pixels, labels in val_loader:
                pixels = pixels.to(device)
                labels = labels.to(device)
                outputs = backbone(pixel_values=pixels)
                cls_tok = outputs.last_hidden_state[:, 0, :]
                logits  = head(cls_tok).squeeze(-1)
                val_loss    += criterion(logits, labels).item()
                preds        = (torch.sigmoid(logits) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                if device.type == "mps":
                    torch.mps.empty_cache()

        val_acc  = val_correct / n_val
        val_loss = val_loss / len(val_loader)
        elapsed  = time.time() - t_epoch

        print(f"\n  Epoch {epoch}/{FINETUNE_EPOCHS}  "
              f"train_loss={mean_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}  "
              f"time={elapsed/60:.1f}min")

        history.append({
            "epoch": epoch, "train_loss": mean_loss, "train_acc": train_acc,
            "val_loss": val_loss, "val_acc": val_acc,
        })

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "backbone_state": backbone.state_dict(),
                "val_acc": val_acc,
                "train_acc": train_acc,
                "history": history,
            }, str(MODEL_PATH))
            print(f"  ✓ Best model saved → {MODEL_PATH}  (val_acc={val_acc:.4f})")

    print(f"\n  Fine-tuning complete. Best val_acc: {best_val_acc:.4f}")
    print(f"  {'Epoch':<6} {'Train Loss':>12} {'Train Acc':>10} {'Val Loss':>10} {'Val Acc':>10}")
    for h in history:
        print(f"  {h['epoch']:<6} {h['train_loss']:>12.4f} {h['train_acc']:>10.4f} "
              f"{h['val_loss']:>10.4f} {h['val_acc']:>10.4f}")


def main():
    print()
    print("="*70)
    print("  FINE-TUNE DINOv2  (standalone)")
    print("="*70)
    print(f"  Epochs      : {FINETUNE_EPOCHS}")
    print(f"  Batch size  : {FINETUNE_BATCH}")
    print(f"  Model output: {MODEL_PATH}")

    phish_paths, benign_paths = collect_paths()
    finetune_dinov2(phish_paths, benign_paths)

    print()
    print("="*70)
    print("  FINE-TUNING COMPLETE")
    print(f"  Model saved to: {MODEL_PATH}")
    print("="*70)


if __name__ == "__main__":
    main()