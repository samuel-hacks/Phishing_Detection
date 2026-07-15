"""
=============================================================
VISUAL EXPERIMENT 0  —  Baseline: Direct Screenshot Classification
                        Phishpedia Dataset (29,496 phishing + 30,649 benign)
=============================================================

WHAT THIS IMPLEMENTS  (methodology Case 2 — Direct Classification)
-------------------------------------------------------------------
1. Loads shot.png from phish_sample_30k/ and benign_sample_30k/
2. Extracts a 3072-dimensional DINOv2 descriptor per screenshot:
     v = concat(CLS_768, patch_mean_768, patch_std_768, patch_max_768)
     exactly as specified in Algorithm 4 of the methodology
3. Trains FOUR classifiers on the 3072-d vectors:
     Logistic Regression, Random Forest, Extra Trees, Gradient Boosting
4. Evaluates with 5-fold CV + 80/20 hold-out split
5. Writes visual_experiment_0_baseline.txt

DATASET STRUCTURE (Phishpedia)
-------------------------------
  phish_sample_30k/
    BrandName+YYYY-MM-DD-HH`MM`SS/
      shot.png          ← screenshot  (used here)
      info.txt          ← URL
      html.txt          ← raw HTML
  benign_sample_30k/
    BrandName+YYYY-MM-DD-HH`MM`SS/
      shot.png

TUNE AT TOP
-----------
  N_PER_CLASS  = 500   # samples per class for this run
                        # set to 0 to use ALL available samples
  BATCH_SIZE   = 32    # DINOv2 inference batch size (reduce if OOM)

RUN
---
  python visual_experiment_0_baseline.py
"""

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

from xgboost import XGBClassifier

import sys, os, csv, random, time, textwrap, json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split,
                                      StratifiedKFold,
                                      cross_val_score)
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, classification_report)
# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT     = Path(__file__).parent
PHISH_DIR     = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR    = REPO_ROOT / "benign_sample_30k"
FEATURES_PATH = REPO_ROOT / "visual_exp0_features.npz"   # cache
REPORT_PATH   = REPO_ROOT / "visual_experiment_0_baseline.txt"

# ── TUNE THESE ────────────────────────────────────────────────────────────────
N_PER_CLASS  = 0      # 0 = use ALL available samples (29,496 ph + 30,649 benign)
BATCH_SIZE   = 64     # M5 MPS can handle larger batches
RANDOM_SEED  = 42
TEST_SIZE    = 0.20
DINOV2_MODEL = "facebook/dinov2-base"

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def hdr(t: str):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m: str):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0 — COLLECT SHOT.PNG PATHS FROM BOTH DATASET FOLDERS
# ═════════════════════════════════════════════════════════════════════════════

def collect_paths(n_per_class: int) -> Tuple[List[Path], List[Path]]:
    hdr("STEP 0 — COLLECTING DATASET PATHS")

    for d, name in [(PHISH_DIR, "phish_sample_30k"),
                    (BENIGN_DIR, "benign_sample_30k")]:
        if not d.exists():
            print(f"\n  [ERROR] Not found: {d}")
            print(f"  Expected folder: {name}/  inside {REPO_ROOT}")
            sys.exit(1)

    def gather(base: Path) -> List[Path]:
        shots = []
        for folder in base.iterdir():
            if not folder.is_dir():
                continue
            shot = folder / "shot.png"
            if shot.exists():
                shots.append(shot)
        return shots

    all_phish  = gather(PHISH_DIR)
    all_benign = gather(BENIGN_DIR)

    print(f"\n  Found on disk:")
    print(f"    Phishing shots : {len(all_phish):,}")
    print(f"    Benign shots   : {len(all_benign):,}")

    # sample
    random.shuffle(all_phish)
    random.shuffle(all_benign)

    if n_per_class > 0:
        all_phish  = all_phish[:n_per_class]
        all_benign = all_benign[:n_per_class]
    else:
        # use minimum of both so classes are balanced
        n = min(len(all_phish), len(all_benign))
        all_phish  = all_phish[:n]
        all_benign = all_benign[:n]

    print(f"\n  Using for this run:")
    print(f"    Phishing : {len(all_phish):,}")
    print(f"    Benign   : {len(all_benign):,}")
    print(f"    Total    : {len(all_phish)+len(all_benign):,}")

    if n_per_class == 0:
        print(f"\n  N_PER_CLASS=0 → using all available (balanced to {len(all_phish):,} each)")

    return all_phish, all_benign


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — EXTRACT 3072-DIM DINOv2 DESCRIPTORS  (batched)
#
#   v = concat(CLS_token_768, patch_mean_768, patch_std_768, patch_max_768)
#   = 3072 dimensions  (exactly as in Algorithm 4 of the methodology)
# ═════════════════════════════════════════════════════════════════════════════

def extract_descriptors(
    phish_paths: List[Path],
    benign_paths: List[Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns X (n, 3072) float32,  y (n,) int32   [1=phishing, 0=benign]
    Caches result to FEATURES_PATH so reruns are instant.
    """
    hdr("STEP 1 — EXTRACTING DINOv2 DESCRIPTORS  (3072-d per image)")

    # ── check cache ───────────────────────────────────────────────────────────
    cache_key = f"{len(phish_paths)}_{len(benign_paths)}_{RANDOM_SEED}"
    if FEATURES_PATH.exists():
        data = np.load(str(FEATURES_PATH), allow_pickle=True)
        if str(data.get("cache_key","")) == cache_key:
            X = data["X"]; y = data["y"]
            print(f"\n  Loaded cached features  {X.shape}  from {FEATURES_PATH}")
            print(f"  (Delete {FEATURES_PATH.name} to force re-extraction)")
            return X, y
        else:
            print(f"\n  Cache exists but N changed — re-extracting.")

    # ── load model ────────────────────────────────────────────────────────────
    step(f"Loading {DINOV2_MODEL}  (~330 MB, downloaded once)")
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"     Device : {device}")
    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL)
    model     = AutoModel.from_pretrained(DINOV2_MODEL).to(device)
    model.eval()
    print(f"     Model loaded.")

    # ── build combined list ───────────────────────────────────────────────────
    all_paths  = phish_paths  + benign_paths
    all_labels = [1]*len(phish_paths) + [0]*len(benign_paths)
    total      = len(all_paths)

    X_list = []
    skip   = 0

    step(f"Extracting features from {total:,} screenshots  (batch={BATCH_SIZE})")

    for batch_start in range(0, total, BATCH_SIZE):
        batch_paths  = all_paths[batch_start : batch_start + BATCH_SIZE]
        batch_labels = all_labels[batch_start : batch_start + BATCH_SIZE]
        batch_imgs   = []
        valid_idx    = []

        # load images in this batch
        for i, p in enumerate(batch_paths):
            try:
                img = Image.open(p).convert("RGB")
                batch_imgs.append(img)
                valid_idx.append(i)
            except Exception as e:
                skip += 1

        if not batch_imgs:
            continue

        # DINOv2 forward pass
        try:
            with torch.no_grad():
                inputs  = processor(images=batch_imgs,
                                    return_tensors="pt").to(device)
                outputs = model(**inputs)
                hs      = outputs.last_hidden_state  # (B, 197, 768)

                cls_tok    = hs[:, 0, :]             # (B, 768)
                patches    = hs[:, 1:, :]            # (B, 196, 768)
                patch_mean = patches.mean(dim=1)     # (B, 768)
                patch_std  = patches.std(dim=1)      # (B, 768)
                patch_max  = patches.max(dim=1).values  # (B, 768)

                # 3072-d descriptor
                desc = torch.cat([cls_tok, patch_mean,
                                  patch_std, patch_max], dim=-1)
                desc_np = desc.cpu().numpy()          # (B, 3072)

        except Exception as e:
            print(f"\n     [BATCH ERROR] {e}")
            skip += len(batch_imgs)
            continue

        for v in desc_np:
            X_list.append(v)

        done = batch_start + len(batch_imgs)
        pct  = done / total * 100
        print(f"     [{done:>5}/{total}  {pct:5.1f}%]  "
              f"batch shape {desc_np.shape}  skipped={skip}", end="\r")

        # free MPS memory every 100 batches to prevent OOM
        if device.type == "mps" and (batch_start // BATCH_SIZE) % 100 == 0:
            torch.mps.empty_cache()

        # autosave checkpoint every 500 images — protects overnight runs
        if done % 500 == 0 and X_list:
            X_tmp = np.array(X_list, dtype=np.float32)
            y_tmp = np.array(all_labels[:len(X_list)], dtype=np.int32)
            np.savez_compressed(
                str(FEATURES_PATH) + ".partial",
                X=X_tmp, y=y_tmp,
                cache_key=np.array(f"partial_{done}")
            )

    print()  # newline after progress

    if not X_list:
        print("\n  [ERROR] No descriptors extracted.")
        sys.exit(1)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(all_labels[:len(X_list)], dtype=np.int32)

    print(f"\n  Extracted : {X.shape[0]:,} descriptors  shape={X.shape}")
    print(f"  Skipped   : {skip}")
    print(f"  Phishing  : {int(y.sum()):,}")
    print(f"  Benign    : {int((y==0).sum()):,}")

    # save cache
    np.savez_compressed(
        str(FEATURES_PATH),
        X=X, y=y,
        cache_key=np.array(cache_key)
    )
    print(f"  Cached to : {FEATURES_PATH}")

    return X, y


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — TRAIN + EVALUATE FOUR CLASSIFIERS
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> Dict:
    hdr("STEP 2 — TRAINING CLASSIFIERS  (LR · RF · ET · GB)")

    if len(X) < 20:
        print("  [ERROR] Not enough samples.")
        return {}

    print(f"\n  Samples  : {len(y):,}  |  phishing={int(y.sum()):,}  benign={int((y==0).sum()):,}")
    print(f"  Features : {X.shape[1]}  (CLS 768 + mean 768 + std 768 + max 768)")

    # ── 80/20 stratified split ────────────────────────────────────────────────
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train    : {len(y_tr):,}  |  Test : {len(y_te):,}")

    # ── scale ─────────────────────────────────────────────────────────────────
    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)
    X_all_sc = scaler.transform(X)

    # ── classifiers ───────────────────────────────────────────────────────────
    clfs = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_SEED,
            class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            class_weight="balanced", n_jobs=-1
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            class_weight="balanced", n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            tree_method="hist",   # Keep hist, it's highly optimized for CPU too
            device="cpu",         # <-- CHANGED FROM "mps" TO "cpu"
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1             # Use all Mac CPU cores
        ),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True,
                               random_state=RANDOM_SEED)
    results = {}

    for name, clf in clfs.items():
        step(f"Training: {name}")
        t0 = time.time()
        clf.fit(X_tr_sc, y_tr)
        train_time = time.time() - t0

        y_pred = clf.predict(X_te_sc)

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, zero_division=0)
        rec  = recall_score(y_te, y_pred, zero_division=0)
        f1   = f1_score(y_te, y_pred, zero_division=0)
        cm   = confusion_matrix(y_te, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)

        step("  Running 5-fold CV...")
        cv_acc = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="accuracy")
        cv_f1  = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="f1")

        results[name] = {
            "accuracy": acc, "precision": prec,
            "recall": rec,   "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "cv_f1_mean":  cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
            "train_time":  train_time,
            "clf_report":  classification_report(
                               y_te, y_pred,
                               target_names=["benign","phishing"])
        }

        catch = tp/(tp+fn) if (tp+fn) > 0 else 0
        print(f"\n  ┌─ {name} {'─'*(46-len(name))}┐")
        print(f"  │  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)                    │")
        print(f"  │  Precision  : {prec:.4f}                                   │")
        print(f"  │  Recall     : {rec:.4f}                                   │")
        print(f"  │  F1 Score   : {f1:.4f}                                   │")
        print(f"  │  CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}                 │")
        print(f"  │  CV F1      : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}                 │")
        print(f"  │  TP={tp:>4}  TN={tn:>4}  FP={fp:>4}  FN={fn:>4}              │")
        print(f"  │  Phishing catch rate  : {catch:.1%}                      │")
        print(f"  │  Train time : {train_time:.1f}s                                  │")
        print(f"  └{'─'*50}┘")

    # ── comparison table ──────────────────────────────────────────────────────
    print("\n\n  ── CLASSIFIER COMPARISON ──────────────────────────────────────")
    print(f"  {'Model':<22} {'H/O Acc':>9} {'H/O F1':>8} {'CV Acc':>14} {'CV F1':>14}")
    print(f"  {'─'*22} {'─'*9} {'─'*8} {'─'*14} {'─'*14}")
    best = max(results, key=lambda k: results[k]["cv_acc_mean"])
    for name, r in results.items():
        marker = "  ◄ BEST" if name == best else ""
        print(f"  {name:<22} {r['accuracy']:>9.4f} {r['f1']:>8.4f}"
              f"  {r['cv_acc_mean']:.4f}±{r['cv_acc_std']:.3f}"
              f"  {r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.3f}{marker}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(results: Dict, X: np.ndarray, y: np.ndarray,
                 n_phish: int, n_benign: int):
    hdr("STEP 3 — WRITING REPORT")

    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    def h1(t): lines.extend(["","="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])
    def kv(l, v, ind=4): lines.append(f"{' '*ind}{l:<44} {v}")

    # ── COVER ─────────────────────────────────────────────────────────────────
    lines += [
        "="*70,
        "  VISUAL EXPERIMENT 0 — BASELINE ACCURACY REPORT",
        "  Method   : Direct Screenshot Classification  (Case 2)",
        "  Backbone : facebook/dinov2-base  →  3072-d descriptor",
        "  Models   : Logistic Regression · Random Forest · Extra Trees · Gradient Boosting",
        "  Dataset  : Phishpedia  (phish_sample_30k + benign_sample_30k)",
        f"  Generated: {now}",
        "="*70,
    ]

    lines.append(textwrap.dedent(f"""
  PURPOSE
  -------
  Experiment 0 baseline for the visual detection module.
  Implements Case 2 (Direct Screenshot Classification) from the methodology.
  Four classifiers are trained on DINOv2 3072-d visual descriptors.
  All future visual experiments must beat these numbers.

  Samples used : {len(y):,}  ({int(y.sum()):,} phishing / {int((y==0).sum()):,} benign)
  Available    : {n_phish:,} phishing  /  {n_benign:,} benign  on disk
    """))

    # ── DATASET ───────────────────────────────────────────────────────────────
    h1("SECTION 0 — DATASET")
    kv("Dataset",              "Phishpedia (USENIX 2021)")
    kv("Phishing folder",      str(PHISH_DIR))
    kv("Benign folder",        str(BENIGN_DIR))
    kv("Phishing available",   f"{n_phish:,}  (BrandName+timestamp folders, shot.png)")
    kv("Benign available",     f"{n_benign:,}  (BrandName+timestamp folders, shot.png)")
    kv("Used this run",        f"{len(y):,}  ({N_PER_CLASS} per class, balanced)")
    kv("Feature cache",        str(FEATURES_PATH))

    lines.append(textwrap.dedent("""
  Folder structure:
    phish_sample_30k/
      BrandName+YYYY-MM-DD-HH`MM`SS/
        shot.png          ← screenshot used for feature extraction
        info.txt          ← original URL
        html.txt          ← raw HTML  (used in later experiments)
    benign_sample_30k/
      BrandName+YYYY-MM-DD-HH`MM`SS/
        shot.png

  Brand examples in phishing set:
    Outlook, Google Inc., PayPal Inc., 1&1 Ionos, ...
  These are the brands being impersonated by phishing pages.
    """))

    # ── FEATURE DESCRIPTOR ────────────────────────────────────────────────────
    h1("SECTION 1 — VISUAL FEATURE DESCRIPTOR  (3072 dimensions)")
    lines.append(textwrap.dedent(f"""
  Backbone    : facebook/dinov2-base
  Parameters  : 86 million
  Pretrained  : LVD-142M  (142 million images, self-supervised)
  Input size  : 224 × 224 px  (processor handles resize)
  Token layout: 1 CLS token + 196 patch tokens  (14×14 spatial grid)

  Descriptor construction  (Algorithm 4 from methodology):
  ┌──────────────────┬───────┬─────────────────────────────────────────┐
  │ Component        │  Dims │ What it captures                        │
  ├──────────────────┼───────┼─────────────────────────────────────────┤
  │ CLS token        │   768 │ Global semantic identity of full page   │
  │ patch_mean       │   768 │ Average content across 196 patches      │
  │ patch_std        │   768 │ Visual variance / texture complexity     │
  │ patch_max        │   768 │ Most salient visual region (logo/form)  │
  ├──────────────────┼───────┼─────────────────────────────────────────┤
  │ TOTAL            │  3072 │ Complete visual fingerprint             │
  └──────────────────┴───────┴─────────────────────────────────────────┘

  Feature matrix shape : {X.shape[0]:,} × {X.shape[1]}
  Phishing             : {int(y.sum()):,}  (label = 1)
  Benign               : {int((y==0).sum()):,}  (label = 0)
    """))

    # ── ACCURACY RESULTS ──────────────────────────────────────────────────────
    h1("SECTION 2 — BASELINE ACCURACY RESULTS  ← KEY OUTPUT")

    if not results:
        lines.append("\n  Not enough data.")
    else:
        best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])

        # summary table
        lines.append("")
        lines.append(f"  {'Model':<24} {'H/O Acc':>9} {'H/O F1':>8}"
                     f" {'CV Accuracy':>16} {'CV F1':>16}")
        lines.append(f"  {'─'*24} {'─'*9} {'─'*8} {'─'*16} {'─'*16}")
        for name, r in results.items():
            m = "  ◄ BEST" if name == best_name else ""
            lines.append(
                f"  {name:<24} {r['accuracy']:>9.4f} {r['f1']:>8.4f}"
                f"  {r['cv_acc_mean']:.4f}±{r['cv_acc_std']:.3f}"
                f"   {r['cv_f1_mean']:.4f}±{r['cv_f1_std']:.3f}{m}"
            )

        # per-classifier detail
        for name, r in results.items():
            h2(f"{name}{'  ← BEST' if name==best_name else ''}")
            n_test = r["tn"]+r["fp"]+r["fn"]+r["tp"]
            catch  = r["tp"]/(r["tp"]+r["fn"]) if (r["tp"]+r["fn"]) > 0 else 0
            alarm  = r["fp"]/(r["fp"]+r["tn"]) if (r["fp"]+r["tn"]) > 0 else 0
            lines.append("")
            lines.append(f"    ┌{'─'*54}┐")
            lines.append(f"    │  Hold-out test  ({n_test} samples, 20% split)       │")
            lines.append(f"    │  Accuracy   : {r['accuracy']:.4f}  ({r['accuracy']*100:.2f}%)                 │")
            lines.append(f"    │  Precision  : {r['precision']:.4f}                                │")
            lines.append(f"    │  Recall     : {r['recall']:.4f}                                │")
            lines.append(f"    │  F1 Score   : {r['f1']:.4f}                                │")
            lines.append(f"    ├{'─'*54}┤")
            lines.append(f"    │  5-Fold Cross Validation                          │")
            lines.append(f"    │  CV Accuracy: {r['cv_acc_mean']:.4f} ± {r['cv_acc_std']:.4f}                      │")
            lines.append(f"    │  CV F1      : {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}                      │")
            lines.append(f"    ├{'─'*54}┤")
            lines.append(f"    │  Confusion Matrix                                 │")
            lines.append(f"    │    TP={r['tp']:>4}  TN={r['tn']:>4}  FP={r['fp']:>4}  FN={r['fn']:>4}          │")
            lines.append(f"    │    Phishing catch rate  : {catch:.1%}                  │")
            lines.append(f"    │    False alarm rate     : {alarm:.1%}                  │")
            lines.append(f"    │    Train time           : {r['train_time']:.1f}s                    │")
            lines.append(f"    └{'─'*54}┘")
            lines.append("")
            lines.append("    Full classification report:")
            for l in r["clf_report"].split("\n"):
                lines.append(f"      {l}")

        # interpretation
        best = results[best_name]
        h2("Interpretation")
        lines.append(textwrap.dedent(f"""
  Best classifier : {best_name}
  CV Accuracy     : {best['cv_acc_mean']*100:.2f}% ± {best['cv_acc_std']*100:.2f}%
  Hold-out F1     : {best['f1']:.4f}

  These are the BASELINE FLOOR numbers.
  Every future visual experiment must beat them.

  What the metrics mean:
    Accuracy  — overall correct classifications
    Recall    — phishing pages caught  (most important metric;
                missing a phishing page is worse than a false alarm)
    Precision — of pages called phishing, how many actually were
    F1        — harmonic mean of precision and recall

  What comes next:
    Visual Exp 1 : Use ALL {n_phish:,} phishing + {n_benign:,} benign  (N_PER_CLASS=0)
    Visual Exp 2 : Fine-tune DINOv2 on Phishpedia screenshots
    Visual Exp 3 : Case 1  — reference-based comparison with brand DB
    Visual Exp 4 : Case 3  — brand attribution  (top-10 brands + unknown)
    Visual Exp 5 : Combine DOM features + visual descriptor  →  fusion model
        """))

    # ── METHODOLOGY ───────────────────────────────────────────────────────────
    h1("SECTION 3 — THREE VISUAL DETECTION CASES")
    lines.append(textwrap.dedent("""
  Case 1 — Reference-based comparison
    Formula : Spair = 0.7 × Sregion + 0.3 × Spix
    Needs   : Brand reference screenshot database
    Output  : MATCHES_LEGITIMATE / POTENTIAL_PHISHING / LIKELY_SAFE
    Status  : NOT this experiment  (needs reference DB — use targetlist dataset)

  Case 2 — Direct screenshot classification  [THIS EXPERIMENT]
    Descriptor : 3072-d  (CLS + patch_mean + patch_std + patch_max)
    Classifiers: LR, RF, ET, GB
    Output     : phishing / benign  with probability
    Status     : COMPLETE  —  results in Section 2 above

  Case 3 — Brand modelling
    Maps screenshots to top-10 brands + unknown
    Needs   : Brand-labelled data  (Phishpedia folder names = brand names)
    Heads   : Classical (RF/LR) + neural (MLP, 1D-CNN)
    Status  : NOT this experiment  (next experiment after Case 2 baseline)
    """))

    h1("END OF VISUAL EXPERIMENT 0 BASELINE REPORT")

    text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write(text)
    print(f"  Report written → {REPORT_PATH}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 0 — DINOv2 Direct Classification Baseline")
    print("="*70)
    print(f"  Phishing dir  : {PHISH_DIR}")
    print(f"  Benign dir    : {BENIGN_DIR}")
    print(f"  N per class   : {N_PER_CLASS}  (0 = all available)")
    print(f"  Batch size    : {BATCH_SIZE}")
    print(f"  Feature cache : {FEATURES_PATH}")
    print(f"  Report        : {REPORT_PATH}")

    # 0 — collect paths
    phish_paths, benign_paths = collect_paths(N_PER_CLASS)
    n_phish_disk = len(list(PHISH_DIR.iterdir()))
    n_benign_disk = len(list(BENIGN_DIR.iterdir()))

    # 1 — extract 3072-d descriptors
    X, y = extract_descriptors(phish_paths, benign_paths)

    # 2 — train + evaluate
    results = train_and_evaluate(X, y)

    # 3 — write report
    write_report(results, X, y, n_phish_disk, n_benign_disk)

    # ── final summary ──────────────────────────────────────────────────────────
    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 0 COMPLETE")
    print("  ─────────────────────────────────────────────────────────────────")
    if results:
        best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])
        print(f"  Samples : {len(y):,}  ({int(y.sum()):,} phishing / {int((y==0).sum()):,} benign)")
        print(f"  Dims    : {X.shape[1]}  (CLS+mean+std+max)")
        print()
        for name, r in results.items():
            m = "  ◄ BEST" if name == best_name else ""
            print(f"  {name:<24}  Acc={r['accuracy']:.4f}  "
                  f"F1={r['f1']:.4f}  CV={r['cv_acc_mean']:.4f}±{r['cv_acc_std']:.3f}{m}")
    print("  ─────────────────────────────────────────────────────────────────")
    print(f"  Report  : {REPORT_PATH}")
    print(f"  Cache   : {FEATURES_PATH}  (rerun is instant)")
    print("="*70)


if __name__ == "__main__":
    main()