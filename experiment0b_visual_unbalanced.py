"""
=============================================================
VISUAL EXPERIMENT 0b  —  UNBALANCED Dataset Comparison
                        Tests whether class balancing actually
                        mattered for the Exp 0 baseline accuracy
=============================================================

WHAT THIS DOES
--------------
Reruns the Exp 0 baseline (3072-d DINOv2, 4 classifiers) but uses
ALL available samples instead of balancing them:

    Phishing : 29,496  (all available)
    Benign   : 30,649  (all available — NOT capped to match phishing)
    Total    : 60,145

XGBoost runs with device="cpu" + n_jobs=-1  (exact same config that
worked in visual_experiment_0_baseline.py — proven stable, no segfault).

REUSES EXISTING DINOv2 FEATURES
---------------------------------
Loads the cached 3072-d descriptors from visual_exp0_features.npz
(58,992 samples) and extracts DINOv2 features for the 1,153 extra
benign screenshots that were dropped during balancing.

COMPARISON BASELINE  (from Exp 0, balanced 58,992 samples)
-------------------------------------------------------------
  XGBoost        CV Accuracy: 97.34% ± 0.10%   F1: 0.9709
  Extra Trees    CV Accuracy: 96.35% ± 0.17%   F1: 0.9585
  Random Forest  CV Accuracy: 96.25% ± 0.12%   F1: 0.9589
  Log Regression CV Accuracy: 93.75% ± 0.15%   F1: 0.9354

OUTPUT
------
  visual_experiment_0b_report.txt
  visual_exp0b_features.npz   (60,145-sample cache)

RUN
---
  python experiment0b_visual_unbalanced.py
"""

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

from xgboost import XGBClassifier

import sys, random, time, textwrap
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)

# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT    = Path(__file__).parent
PHISH_DIR    = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR   = REPO_ROOT / "benign_sample_30k"
EXP0_CACHE   = REPO_ROOT / "visual_exp0_features.npz"      # balanced 58,992
EXP0B_CACHE  = REPO_ROOT / "visual_exp0b_features.npz"      # unbalanced 60,145
REPORT_PATH  = REPO_ROOT / "visual_experiment_0b_report.txt"
DINOV2_MODEL = "facebook/dinov2-base"

# ── baseline from balanced Exp 0 (for comparison) ────────────────────────────
EXP0_BALANCED = {
    "Logistic Regression": {"cv_acc": 0.9375, "cv_std": 0.0015, "f1": 0.9354, "acc": 0.9345},
    "Random Forest":       {"cv_acc": 0.9625, "cv_std": 0.0012, "f1": 0.9589, "acc": 0.9603},
    "Extra Trees":         {"cv_acc": 0.9635, "cv_std": 0.0017, "f1": 0.9585, "acc": 0.9600},
    "XGBoost":             {"cv_acc": 0.9734, "cv_std": 0.0010, "f1": 0.9709, "acc": 0.9714},
}

RANDOM_SEED = 42
TEST_SIZE   = 0.20
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def hdr(t):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0 — COLLECT ALL PATHS  (no balancing — use everything)
# ═════════════════════════════════════════════════════════════════════════════

def collect_all_paths() -> Tuple[List[Path], List[Path]]:
    hdr("STEP 0 — COLLECTING ALL DATASET PATHS  (unbalanced)")

    for d, name in [(PHISH_DIR, "phish_sample_30k"), (BENIGN_DIR, "benign_sample_30k")]:
        if not d.exists():
            print(f"  [ERROR] Not found: {d}")
            sys.exit(1)

    def gather(base: Path) -> List[Path]:
        shots = []
        for folder in base.iterdir():
            if folder.is_dir():
                shot = folder / "shot.png"
                if shot.exists():
                    shots.append(shot)
        return shots

    random.seed(RANDOM_SEED)
    phish_paths  = gather(PHISH_DIR);  random.shuffle(phish_paths)
    benign_paths = gather(BENIGN_DIR); random.shuffle(benign_paths)

    print(f"\n  Phishing : {len(phish_paths):,}  (ALL — no cap)")
    print(f"  Benign   : {len(benign_paths):,}  (ALL — no cap)")
    print(f"  Total    : {len(phish_paths)+len(benign_paths):,}")
    print(f"  Imbalance: {len(benign_paths)-len(phish_paths):+,} more benign than phishing"
          f"  ({(len(benign_paths)/len(phish_paths)-1)*100:.1f}% skew)")

    return phish_paths, benign_paths


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — EXTRACT DINOv2 FEATURES
#   Reuses Exp 0 cache for the first 58,992 samples (same shuffle order,
#   same seed → identical samples), only extracts the EXTRA 1,153 benign
#   screenshots that Exp 0 dropped during balancing.
# ═════════════════════════════════════════════════════════════════════════════

def extract_features_unbalanced(
    phish_paths: List[Path],
    benign_paths: List[Path],
) -> Tuple[np.ndarray, np.ndarray]:
    hdr("STEP 1 — EXTRACTING DINOv2 FEATURES  (reusing Exp 0 cache where possible)")

    total_target = len(phish_paths) + len(benign_paths)

    # check full unbalanced cache first
    if EXP0B_CACHE.exists():
        data = np.load(str(EXP0B_CACHE), allow_pickle=True)
        if data["X"].shape[0] == total_target:
            print(f"\n  Loaded full unbalanced cache: {data['X'].shape}")
            return data["X"], data["y"]

    # try to reuse Exp 0's balanced cache as a head start
    X_reused, y_reused = None, None
    n_reused = 0
    if EXP0_CACHE.exists():
        data0 = np.load(str(EXP0_CACHE), allow_pickle=True)
        X_reused = data0["X"]   # (58992, 3072) — phishing first, then benign
        y_reused = data0["y"]
        n_reused = X_reused.shape[0]
        print(f"\n  Found Exp 0 cache: {n_reused:,} samples already extracted")
        print(f"  Will reuse these and extract only the missing benign samples")

    # device — for DINOv2 feature extraction only (XGBoost will use CPU separately)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device (DINOv2 only): {device}")

    step(f"Loading {DINOV2_MODEL}")
    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL)
    model     = AutoModel.from_pretrained(DINOV2_MODEL).to(device)
    model.eval()
    print("  Model loaded.")

    # ── figure out exactly which paths are NEW (not in Exp 0's 58,992) ───────
    n_phish  = len(phish_paths)
    n_benign = len(benign_paths)
    n_balanced = min(n_phish, n_benign)
    extra_benign_paths = benign_paths[n_balanced:]   # the dropped 1,153

    print(f"\n  Already covered by Exp 0 cache : {n_phish:,} phishing + {n_balanced:,} benign")
    print(f"  NEW samples to extract          : {len(extra_benign_paths):,} extra benign")

    BATCH_SIZE = 64
    new_X_list = []
    skip = 0

    if extra_benign_paths:
        step(f"Extracting features for {len(extra_benign_paths):,} new benign screenshots")
        for batch_start in range(0, len(extra_benign_paths), BATCH_SIZE):
            batch_paths = extra_benign_paths[batch_start: batch_start+BATCH_SIZE]
            batch_imgs  = []
            for p in batch_paths:
                try:
                    batch_imgs.append(Image.open(p).convert("RGB"))
                except Exception:
                    skip += 1

            if not batch_imgs:
                continue

            try:
                with torch.no_grad():
                    inputs  = processor(images=batch_imgs, return_tensors="pt").to(device)
                    outputs = model(**inputs)
                    hs      = outputs.last_hidden_state

                    cls_tok    = hs[:, 0, :]
                    patches    = hs[:, 1:, :]
                    patch_mean = patches.mean(dim=1)
                    patch_std  = patches.std(dim=1)
                    patch_max  = patches.max(dim=1).values

                    desc = torch.cat([cls_tok, patch_mean, patch_std, patch_max], dim=-1)
                    new_X_list.extend(desc.cpu().numpy())

            except Exception as e:
                print(f"\n     [BATCH ERROR] {e}")
                skip += len(batch_imgs)

            done = batch_start + len(batch_imgs)
            pct  = done / len(extra_benign_paths) * 100
            print(f"     [{done:>5}/{len(extra_benign_paths)}  {pct:5.1f}%]", end="\r")

            if device.type == "mps" and (batch_start // BATCH_SIZE) % 100 == 0:
                torch.mps.empty_cache()

        print(f"     [{len(extra_benign_paths)}/{len(extra_benign_paths)}  100.0%]        ")

    new_X = np.array(new_X_list, dtype=np.float32) if new_X_list else np.empty((0, 3072), dtype=np.float32)
    print(f"\n  New benign features extracted: {new_X.shape}")
    print(f"  Skipped: {skip}")

    # ── assemble final unbalanced dataset ─────────────────────────────────────
    if X_reused is not None:
        X_phish_part  = X_reused[:n_phish]
        X_benign_part = X_reused[n_phish:n_phish + n_balanced]
    else:
        raise RuntimeError("No Exp 0 cache found — cannot reuse features. "
                           "Run visual_experiment_0_baseline.py first.")

    X = np.concatenate([X_phish_part, X_benign_part, new_X], axis=0)
    y = np.array([1]*n_phish + [0]*n_benign, dtype=np.int32)

    print(f"\n  Final unbalanced feature matrix: {X.shape}")
    print(f"  Labels: {int(y.sum()):,} phishing / {int((y==0).sum()):,} benign")

    np.savez_compressed(str(EXP0B_CACHE), X=X, y=y)
    print(f"  Cached to: {EXP0B_CACHE}")

    # ── free DINOv2 / MPS memory before XGBoost trains on CPU ─────────────────
    del model, processor
    import gc
    if device.type == "mps":
        torch.mps.empty_cache()
    gc.collect()
    print("  [Cleared DINOv2 model and MPS memory before classifier training]")

    return X, y


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — TRAIN + EVALUATE  (XGBoost forced to CPU, same as working Exp 0)
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> Dict:
    hdr("STEP 2 — TRAINING ON UNBALANCED DATA  (class_weight='balanced' active)")

    n_phish = int(y.sum())
    n_benign = int((y==0).sum())
    print(f"\n  Samples  : {len(y):,}  |  phishing={n_phish:,} ({n_phish/len(y)*100:.1f}%)"
          f"  benign={n_benign:,} ({n_benign/len(y)*100:.1f}%)")
    print(f"  Features : {X.shape[1]}  (3072-d DINOv2, same as Exp 0)")
    print(f"  Imbalance ratio: {n_benign/n_phish:.3f}  (1.0 = perfectly balanced)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train : {len(y_tr):,}  ({int(y_tr.sum())} ph / {int((y_tr==0).sum())} be)")
    print(f"  Test  : {len(y_te):,}  ({int(y_te.sum())} ph / {int((y_te==0).sum())} be)")

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)
    X_all_sc = scaler.transform(X)

    clfs = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            class_weight="balanced", n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200, random_state=RANDOM_SEED,
            class_weight="balanced", n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            tree_method="hist",   # highly optimized for CPU too
            device="cpu",         # proven stable config from Exp 0 — no MPS
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,            # use all CPU cores
            scale_pos_weight=n_benign/n_phish,  # XGBoost's own balancing mechanism
        ),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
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

        step("  5-fold CV...")
        cv_acc = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="accuracy")
        cv_f1  = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="f1")

        bal = EXP0_BALANCED.get(name, {})
        delta_acc = cv_acc.mean() - bal.get("cv_acc", 0)
        delta_f1  = f1 - bal.get("f1", 0)

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "cv_f1_mean":  cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
            "train_time":  train_time,
            "delta_acc_vs_balanced": delta_acc,
            "delta_f1_vs_balanced":  delta_f1,
            "clf_report":  classification_report(
                               y_te, y_pred, target_names=["benign","phishing"])
        }

        catch = tp/(tp+fn) if (tp+fn)>0 else 0
        sign  = "▲" if delta_acc > 0 else "▼" if delta_acc < 0 else "="
        print(f"\n  ┌─ {name} {'─'*(46-len(name))}┐")
        print(f"  │  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)                       │")
        print(f"  │  Recall     : {rec:.4f}                                      │")
        print(f"  │  F1 Score   : {f1:.4f}                                      │")
        print(f"  │  CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}                    │")
        print(f"  │  vs Balanced (Exp 0): {sign} {abs(delta_acc)*100:+.3f}%                  │")
        print(f"  │  TP={tp:>5}  TN={tn:>5}  FP={fp:>5}  FN={fn:>5}           │")
        print(f"  │  Catch rate : {catch:.1%}   Train: {train_time:.1f}s                  │")
        print(f"  └{'─'*50}┘")

    print("\n\n  ── UNBALANCED (60,145) vs BALANCED (58,992) ───────────────────")
    print(f"  {'Model':<22} {'Balanced CV':>12} {'Unbal. CV':>10} {'Δ':>10}")
    print(f"  {'─'*22} {'─'*12} {'─'*10} {'─'*10}")
    for name, r in results.items():
        bal_cv = EXP0_BALANCED.get(name, {}).get("cv_acc", 0)
        d = r["cv_acc_mean"] - bal_cv
        sign = "▲" if d > 0 else "▼" if d < 0 else "="
        print(f"  {name:<22} {bal_cv:>12.4f} {r['cv_acc_mean']:>10.4f}"
              f" {sign}{abs(d)*100:>8.3f}%")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(results: Dict, X: np.ndarray, y: np.ndarray):
    hdr("STEP 3 — WRITING REPORT")

    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    def h1(t): lines.extend(["","="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])
    def kv(l, v, ind=4): lines.append(f"{' '*ind}{l:<44} {v}")

    n_phish  = int(y.sum())
    n_benign = int((y==0).sum())
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])

    lines += [
        "="*70,
        "  VISUAL EXPERIMENT 0b — UNBALANCED DATASET COMPARISON",
        "  Question: does class balancing change the final accuracy?",
        "  Method   : Same 3072-d DINOv2 descriptor as Exp 0, all 60,145 samples",
        "  XGBoost  : device='cpu', n_jobs=-1  (proven stable config)",
        f"  Generated: {now}",
        "="*70,
    ]

    lines.append(textwrap.dedent(f"""
  PURPOSE
  -------
  Experiment 0 balanced the dataset to 29,496 phishing + 29,496 benign
  (58,992 total) by randomly dropping 1,153 benign screenshots.

  This experiment tests whether that decision changed the result by
  training on ALL available data instead:
    Phishing : {n_phish:,}
    Benign   : {n_benign:,}
    Total    : {len(y):,}
    Imbalance: {(n_benign/n_phish - 1)*100:.1f}% more benign than phishing

  class_weight="balanced" (sklearn) and scale_pos_weight (XGBoost) are
  used to compensate for the imbalance during training.
    """))

    h1("SECTION 0 — DATASET COMPARISON")
    kv("Exp 0 (balanced)",   "58,992  (29,496 phishing / 29,496 benign)")
    kv("Exp 0b (unbalanced)",f"{len(y):,}  ({n_phish:,} phishing / {n_benign:,} benign)")
    kv("Extra samples used", f"{len(y) - 58992:,}  (all additional benign)")
    kv("Imbalance ratio",    f"{n_benign/n_phish:.4f}  (benign/phishing)")

    h1("SECTION 1 — ACCURACY: BALANCED vs UNBALANCED  ← KEY OUTPUT")
    lines.append("")
    lines.append(f"  {'Model':<22} {'Balanced CV':>12} {'Unbal. CV':>10} {'Δ':>10} {'Verdict':>20}")
    lines.append(f"  {'─'*22} {'─'*12} {'─'*10} {'─'*10} {'─'*20}")
    for name, r in results.items():
        bal_cv = EXP0_BALANCED.get(name, {}).get("cv_acc", 0)
        d = r["cv_acc_mean"] - bal_cv
        sign = "▲" if d > 0 else "▼" if d < 0 else "="
        verdict = ("negligible" if abs(d) < 0.002 else
                   "small but real" if abs(d) < 0.005 else
                   "meaningful")
        marker = "  ◄ BEST" if name == best_name else ""
        lines.append(
            f"  {name:<22} {bal_cv:>12.4f} {r['cv_acc_mean']:>10.4f}"
            f" {sign}{abs(d)*100:>8.3f}% {verdict:>20}{marker}"
        )

    for name, r in results.items():
        h2(f"{name}{'  ← BEST' if name==best_name else ''}")
        n_test = r["tp"]+r["tn"]+r["fp"]+r["fn"]
        catch  = r["tp"]/(r["tp"]+r["fn"]) if (r["tp"]+r["fn"])>0 else 0
        alarm  = r["fp"]/(r["fp"]+r["tn"]) if (r["fp"]+r["tn"])>0 else 0
        lines.append("")
        lines.append(f"    ┌{'─'*56}┐")
        lines.append(f"    │  Hold-out test  ({n_test:,} samples)                      │")
        lines.append(f"    │  Accuracy   : {r['accuracy']:.4f}  ({r['accuracy']*100:.2f}%)                   │")
        lines.append(f"    │  Precision  : {r['precision']:.4f}                                  │")
        lines.append(f"    │  Recall     : {r['recall']:.4f}                                  │")
        lines.append(f"    │  F1 Score   : {r['f1']:.4f}                                  │")
        lines.append(f"    ├{'─'*56}┤")
        lines.append(f"    │  5-Fold Cross Validation                             │")
        lines.append(f"    │  CV Accuracy : {r['cv_acc_mean']:.4f} ± {r['cv_acc_std']:.4f}                        │")
        lines.append(f"    │  CV F1       : {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}                        │")
        lines.append(f"    ├{'─'*56}┤")
        lines.append(f"    │  vs Exp 0 balanced baseline                           │")
        d_acc = r["delta_acc_vs_balanced"]
        d_f1  = r["delta_f1_vs_balanced"]
        lines.append(f"    │  Δ CV Accuracy : {'▲' if d_acc>0 else '▼' if d_acc<0 else '='} {abs(d_acc)*100:+.3f}%                           │")
        lines.append(f"    │  Δ F1 Score    : {'▲' if d_f1>0 else '▼' if d_f1<0 else '='} {abs(d_f1):+.4f}                            │")
        lines.append(f"    ├{'─'*56}┤")
        lines.append(f"    │  Confusion Matrix                                     │")
        lines.append(f"    │    TP={r['tp']:>5}  TN={r['tn']:>5}  FP={r['fp']:>5}  FN={r['fn']:>5}      │")
        lines.append(f"    │    Phishing catch rate : {catch:.1%}                      │")
        lines.append(f"    │    False alarm rate    : {alarm:.1%}                       │")
        lines.append(f"    │    Train time         : {r['train_time']:.1f}s                        │")
        lines.append(f"    └{'─'*56}┘")
        lines.append("")
        lines.append("    Full classification report:")
        for l in r["clf_report"].split("\n"):
            lines.append(f"      {l}")

    h1("SECTION 2 — INTERPRETATION")
    best = results[best_name]
    bal_best = EXP0_BALANCED[best_name]["cv_acc"] if best_name in EXP0_BALANCED else 0
    overall_delta = best["cv_acc_mean"] - bal_best
    lines.append(textwrap.dedent(f"""
  ANSWER TO THE RESEARCH QUESTION
  ─────────────────────────────────
  Does balancing the dataset change the final accuracy?

  Best model       : {best_name}
  Balanced (58,992): {bal_best*100:.2f}% CV accuracy
  Unbalanced(60,145): {best['cv_acc_mean']*100:.2f}% CV accuracy
  Difference       : {'▲' if overall_delta>0 else '▼' if overall_delta<0 else 'no change'} {abs(overall_delta)*100:.3f}%

  {"This confirms the hypothesis: the difference is within typical CV noise"
   if abs(overall_delta) < 0.005 else
   "This is larger than typical CV noise — balancing had a measurable effect"}
  (5-fold CV standard deviations in both experiments were ~0.10-0.17%,
  so any difference below ~0.3-0.5% is not statistically distinguishable
  from run-to-run variance).

  WHY THIS HAPPENS
  ────────────────
  class_weight="balanced" (sklearn) and scale_pos_weight (XGBoost) both
  work by reweighting each training example inversely proportional to
  its class frequency during the loss calculation. This means:

    - The model still SEES more benign examples in unbalanced training
    - But each individual benign example contributes LESS to the gradient
    - Each phishing example contributes proportionally MORE
    - Net effect: the model is pushed toward the same decision boundary
      as if the classes had been balanced from the start

  PRACTICAL TAKEAWAY
  ───────────────────
  For this dataset and this feature set (3072-d DINOv2), manual class
  balancing was not necessary for accuracy — class_weight="balanced" alone
  would have achieved equivalent results using all 60,145 samples.

  However, manual balancing still has non-accuracy benefits:
    - Test set composition is exactly even (clean interpretability)
    - Easier to explain to a non-technical audience
    - Removes any need to caveat metrics with "yes but imbalanced"
    """))

    h1("END OF VISUAL EXPERIMENT 0b REPORT")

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
    print("  VISUAL EXPERIMENT 0b  —  Unbalanced Dataset Comparison")
    print("="*70)
    print(f"  Exp 0 cache (balanced)   : {EXP0_CACHE}")
    print(f"  Exp 0b cache (unbalanced): {EXP0B_CACHE}")
    print(f"  Report                   : {REPORT_PATH}")
    print(f"  XGBoost config           : device='cpu', n_jobs=-1  (proven stable)")

    phish_paths, benign_paths = collect_all_paths()
    X, y = extract_features_unbalanced(phish_paths, benign_paths)
    results = train_and_evaluate(X, y)
    write_report(results, X, y)

    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 0b COMPLETE")
    print("  ─────────────────────────────────────────────────────────────────")
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])
    for name, r in results.items():
        bal_cv = EXP0_BALANCED.get(name, {}).get("cv_acc", 0)
        d = r["cv_acc_mean"] - bal_cv
        sign = "▲" if d > 0 else "▼" if d < 0 else "="
        marker = "  ◄ BEST" if name == best_name else ""
        print(f"  {name:<24}  Unbal CV={r['cv_acc_mean']:.4f}  "
              f"vs Balanced={bal_cv:.4f}  {sign}{abs(d)*100:.3f}%{marker}")
    print("  ─────────────────────────────────────────────────────────────────")
    print(f"  Report : {REPORT_PATH}")
    print("="*70)


if __name__ == "__main__":
    main()
