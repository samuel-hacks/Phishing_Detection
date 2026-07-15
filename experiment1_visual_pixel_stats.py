"""
=============================================================
VISUAL EXPERIMENT 1  —  DINOv2 + Pixel Statistics (3077-d)
                        Phishpedia Dataset
=============================================================

WHAT THIS DOES
--------------
Extends the Experiment 0 baseline (3072-d DINOv2) by appending
5 self-contained pixel statistics per screenshot:

    v = concat(DINOv2_3072, pixel_stats_5) = 3077 dimensions

The 5 pixel statistics are extracted from each image alone —
no reference image needed:

    1. mean_brightness   — avg pixel intensity (0–255 normalised to 0–1)
    2. colour_variance   — std dev of all pixels (how colourful vs uniform)
    3. edge_density      — fraction of pixels that are edges (Canny detector)
    4. whitespace_ratio  — fraction of near-white pixels (>240 brightness)
    5. contrast          — std dev of grayscale channel

WHY THESE FEATURES
------------------
Phishing pages are visually simpler than legitimate pages:
  - Higher whitespace_ratio    (minimal content, lots of blank space)
  - Lower edge_density         (fewer UI elements, less text)
  - Lower colour_variance      (cloned from a single template)
  - Higher mean_brightness     (white backgrounds dominate)
These patterns are invisible to DINOv2 alone.

BASELINE TO BEAT  (from Experiment 0)
--------------------------------------
  XGBoost        CV Accuracy: 97.34% ± 0.10%   F1: 0.9730
  Extra Trees    CV Accuracy: 96.35% ± 0.17%   F1: 0.9622
  Random Forest  CV Accuracy: 96.25% ± 0.12%   F1: 0.9612
  Log Regression CV Accuracy: 93.75% ± 0.15%   F1: 0.9384

REUSES
------
  visual_exp0_features.npz — DINOv2 features from Exp 0 (loads instantly)

OUTPUT
------
  visual_experiment_1_report.txt
  visual_exp1_features.npz  (3077-d cache for future experiments)

RUN
---
  python experiment1_visual_pixel_stats.py
"""

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

import sys, csv, random, time, textwrap
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict

import numpy as np
import cv2
from PIL import Image

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, confusion_matrix, classification_report)
from xgboost import XGBClassifier

# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT       = Path(__file__).parent
PHISH_DIR       = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR      = REPO_ROOT / "benign_sample_30k"
EXP0_CACHE      = REPO_ROOT / "visual_exp0_features.npz"
EXP1_CACHE      = REPO_ROOT / "visual_exp1_features.npz"
REPORT_PATH     = REPO_ROOT / "visual_experiment_1_report.txt"

# ── baseline from Experiment 0 ────────────────────────────────────────────────
EXP0_RESULTS = {
    "XGBoost":            {"cv_acc": 0.9734, "cv_std": 0.0010, "f1": 0.9709, "acc": 0.9714},
    "Extra Trees":        {"cv_acc": 0.9635, "cv_std": 0.0017, "f1": 0.9585, "acc": 0.9600},
    "Random Forest":      {"cv_acc": 0.9625, "cv_std": 0.0012, "f1": 0.9589, "acc": 0.9603},
    "Logistic Regression":{"cv_acc": 0.9375, "cv_std": 0.0015, "f1": 0.9354, "acc": 0.9345},
}

RANDOM_SEED = 42
TEST_SIZE   = 0.20
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── pixel stat feature names ───────────────────────────────────────────────────
PIXEL_FEATURE_NAMES = [
    "mean_brightness",
    "colour_variance",
    "edge_density",
    "whitespace_ratio",
    "contrast",
]

def hdr(t: str):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m: str):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0 — LOAD EXP 0 FEATURES + COLLECT PATHS IN SAME ORDER
# ═════════════════════════════════════════════════════════════════════════════

def load_exp0_and_paths() -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    hdr("STEP 0 — LOADING EXP 0 FEATURES + DATASET PATHS")

    if not EXP0_CACHE.exists():
        print(f"\n  [ERROR] {EXP0_CACHE} not found.")
        print("  Run visual_experiment_0_baseline.py first to generate the cache.")
        sys.exit(1)

    data = np.load(str(EXP0_CACHE), allow_pickle=True)
    X0   = data["X"]   # (58992, 3072)
    y    = data["y"]   # (58992,)
    print(f"\n  Loaded Exp 0 features : {X0.shape}")
    print(f"  Labels                : {int(y.sum()):,} phishing / {int((y==0).sum()):,} benign")

    # reconstruct paths in the SAME order as Exp 0
    # Exp 0 used: random.shuffle with seed 42, then phish first then benign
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

    n = min(len(phish_paths), len(benign_paths))  # balanced
    all_paths = phish_paths[:n] + benign_paths[:n]

    print(f"  Paths reconstructed   : {len(all_paths):,}")
    assert len(all_paths) == len(X0), \
        f"Path count {len(all_paths)} != feature count {len(X0)}. Delete exp0 cache and rerun Exp 0."

    return X0, y, all_paths


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — EXTRACT 5 PIXEL STATISTICS PER IMAGE
# ═════════════════════════════════════════════════════════════════════════════

def extract_pixel_stats(paths: List[Path]) -> np.ndarray:
    """
    Returns (n, 5) array of pixel statistics.
    All stats are normalised to [0, 1].

    Stats:
      mean_brightness  — mean of all pixels / 255
      colour_variance  — std of all pixels / 255
      edge_density     — fraction of pixels flagged as edges by Canny
      whitespace_ratio — fraction of pixels with brightness > 240/255
      contrast         — std of grayscale channel / 255
    """
    hdr("STEP 1 — EXTRACTING PIXEL STATISTICS  (5 features per image)")

    # check cache
    if EXP1_CACHE.exists():
        data = np.load(str(EXP1_CACHE), allow_pickle=True)
        if "pixel_stats" in data and data["pixel_stats"].shape[0] == len(paths):
            print(f"\n  Loaded cached pixel stats from {EXP1_CACHE}")
            return data["pixel_stats"]

    stats_list = []
    skip       = 0
    total      = len(paths)

    for idx, path in enumerate(paths):
        try:
            img = cv2.imread(str(path))
            if img is None:
                raise ValueError("cv2.imread returned None")

            # resize to 224x224 for consistency with DINOv2 input
            img = cv2.resize(img, (224, 224))

            # BGR to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

            # 1. mean_brightness — overall page lightness
            mean_b = gray.mean() / 255.0

            # 2. colour_variance — std dev across all pixels
            col_var = img.astype(np.float32).std() / 255.0

            # 3. edge_density — Canny edges / total pixels
            edges      = cv2.Canny(img, threshold1=50, threshold2=150)
            edge_dens  = (edges > 0).sum() / (224 * 224)

            # 4. whitespace_ratio — near-white pixels (brightness > 240)
            ws_ratio = (gray > (240/255 * 255)).sum() / (224 * 224)

            # 5. contrast — std dev of grayscale
            contrast = gray.std() / 255.0

            stats_list.append([mean_b, col_var, edge_dens, ws_ratio, contrast])

        except Exception as e:
            stats_list.append([0.0, 0.0, 0.0, 0.0, 0.0])
            skip += 1

        if (idx + 1) % 1000 == 0:
            pct = (idx + 1) / total * 100
            print(f"     [{idx+1:>6}/{total}  {pct:5.1f}%]  skipped={skip}", end="\r")

    print(f"     [{total}/{total}  100.0%]  skipped={skip}        ")

    stats = np.array(stats_list, dtype=np.float32)
    print(f"\n  Pixel stats shape : {stats.shape}")
    print(f"  Skipped           : {skip}")

    # print per-feature statistics
    print(f"\n  Feature statistics (mean ± std across all images):")
    print(f"  {'Feature':<20} {'Phishing mean':>14} {'Benign mean':>12} {'Difference':>12}")
    print(f"  {'─'*20} {'─'*14} {'─'*12} {'─'*12}")
    n_half = len(paths) // 2
    for i, name in enumerate(PIXEL_FEATURE_NAMES):
        ph_mean = stats[:n_half, i].mean()
        be_mean = stats[n_half:, i].mean()
        diff    = ph_mean - be_mean
        print(f"  {name:<20} {ph_mean:>14.4f} {be_mean:>12.4f} {diff:>+12.4f}")

    return stats


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — COMBINE: DINOv2 (3072) + PIXEL STATS (5) = 3077-d
# ═════════════════════════════════════════════════════════════════════════════

def combine_features(X0: np.ndarray, pixel_stats: np.ndarray) -> np.ndarray:
    hdr("STEP 2 — COMBINING FEATURES  (3072 + 5 = 3077 dimensions)")

    X = np.concatenate([X0, pixel_stats], axis=1)
    print(f"\n  DINOv2 features  : {X0.shape[1]}")
    print(f"  Pixel stats      : {pixel_stats.shape[1]}")
    print(f"  Combined         : {X.shape[1]}  ← new feature vector")
    print(f"  Matrix shape     : {X.shape}")

    # cache combined features
    np.savez_compressed(
        str(EXP1_CACHE),
        X=X,
        pixel_stats=pixel_stats,
        feature_names=np.array(
            [f"dinov2_{i}" for i in range(3072)] + PIXEL_FEATURE_NAMES
        )
    )
    print(f"  Cached to        : {EXP1_CACHE}")

    return X


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — TRAIN + EVALUATE
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> Dict:
    hdr("STEP 3 — TRAINING CLASSIFIERS  (LR · RF · ET · XGBoost)")

    print(f"\n  Samples  : {len(y):,}  |  phishing={int(y.sum()):,}  benign={int((y==0).sum()):,}")
    print(f"  Features : {X.shape[1]}  (3072 DINOv2 + 5 pixel stats)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train    : {len(y_tr):,}  |  Test : {len(y_te):,}")

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)
    X_all_sc = scaler.transform(X)

    clfs = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, random_state=RANDOM_SEED, class_weight="balanced"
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
            n_estimators=300, tree_method="hist", device="cpu",
            random_state=RANDOM_SEED, eval_metric="logloss",
            verbosity=0, n_jobs=-1,
        ),
    }

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results = {}

    for name, clf in clfs.items():
        step(f"Training: {name}")
        t0 = time.time()
        clf.fit(X_tr_sc, y_tr)
        train_time = time.time() - t0

        y_pred   = clf.predict(X_te_sc)
        acc      = accuracy_score(y_te, y_pred)
        prec     = precision_score(y_te, y_pred, zero_division=0)
        rec      = recall_score(y_te, y_pred, zero_division=0)
        f1       = f1_score(y_te, y_pred, zero_division=0)
        cm       = confusion_matrix(y_te, y_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)

        step("  5-fold CV...")
        cv_acc = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="accuracy")
        cv_f1  = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="f1")

        # delta vs Exp 0
        exp0 = EXP0_RESULTS.get(name, {})
        delta_acc = cv_acc.mean() - exp0.get("cv_acc", 0)
        delta_f1  = f1 - exp0.get("f1", 0)

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "cv_f1_mean":  cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
            "train_time":  train_time,
            "delta_acc":   delta_acc,
            "delta_f1":    delta_f1,
            "clf_report":  classification_report(
                               y_te, y_pred,
                               target_names=["benign","phishing"])
        }

        sign_acc = "▲" if delta_acc > 0 else "▼"
        sign_f1  = "▲" if delta_f1  > 0 else "▼"
        catch    = tp/(tp+fn) if (tp+fn) > 0 else 0

        print(f"\n  ┌─ {name} {'─'*(46-len(name))}┐")
        print(f"  │  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)                       │")
        print(f"  │  Precision  : {prec:.4f}                                      │")
        print(f"  │  Recall     : {rec:.4f}                                      │")
        print(f"  │  F1 Score   : {f1:.4f}                                      │")
        print(f"  │  CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}                    │")
        print(f"  │  CV F1      : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}                    │")
        print(f"  │  vs Exp 0   : {sign_acc} {abs(delta_acc)*100:+.2f}% accuracy   {sign_f1} {abs(delta_f1):+.4f} F1  │")
        print(f"  │  TP={tp:>5}  TN={tn:>5}  FP={fp:>5}  FN={fn:>5}           │")
        print(f"  │  Catch rate : {catch:.1%}   Train: {train_time:.1f}s                  │")
        print(f"  └{'─'*50}┘")

    # comparison table
    best = max(results, key=lambda k: results[k]["cv_acc_mean"])
    print("\n\n  ── EXPERIMENT 1 vs EXPERIMENT 0 ───────────────────────────────")
    print(f"  {'Model':<22} {'Exp0 CV':>9} {'Exp1 CV':>9} {'Δ Acc':>8} {'Exp1 F1':>9}")
    print(f"  {'─'*22} {'─'*9} {'─'*9} {'─'*8} {'─'*9}")
    for name, r in results.items():
        exp0_cv = EXP0_RESULTS.get(name, {}).get("cv_acc", 0)
        marker  = "  ◄ BEST" if name == best else ""
        delta   = r["cv_acc_mean"] - exp0_cv
        sign    = "▲" if delta > 0 else "▼"
        print(f"  {name:<22} {exp0_cv:>9.4f} {r['cv_acc_mean']:>9.4f}"
              f" {sign}{abs(delta)*100:>6.2f}% {r['f1']:>9.4f}{marker}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(results: Dict, X: np.ndarray, y: np.ndarray,
                 pixel_stats: np.ndarray):
    hdr("STEP 4 — WRITING REPORT")

    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    def h1(t): lines.extend(["","="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])
    def kv(l, v, ind=4): lines.append(f"{' '*ind}{l:<44} {v}")

    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])

    # COVER
    lines += [
        "="*70,
        "  VISUAL EXPERIMENT 1 — ACCURACY REPORT",
        "  Method   : DINOv2 3072-d  +  5 Pixel Statistics  =  3077-d",
        "  Models   : Logistic Regression · Random Forest · Extra Trees · XGBoost",
        "  Dataset  : Phishpedia  (58,992 screenshots, balanced)",
        f"  Generated: {now}",
        "="*70,
    ]

    lines.append(textwrap.dedent(f"""
  PURPOSE
  -------
  Extends Experiment 0 by appending 5 pixel statistics to the DINOv2
  3072-d descriptor, creating a 3077-d combined feature vector.

  Hypothesis: phishing pages are visually simpler than legitimate pages —
  higher whitespace, fewer edges, lower colour variance.  These patterns
  are not fully captured by DINOv2 alone.  Pixel statistics make them
  explicit and measurable.

  Experiment 0 best (XGBoost): CV Accuracy 97.34% ± 0.10%
  Experiment 1 best ({best_name}): CV Accuracy {results[best_name]['cv_acc_mean']*100:.2f}% ± {results[best_name]['cv_acc_std']*100:.2f}%
  Delta: {'▲' if results[best_name]['cv_acc_mean'] > 0.9734 else '▼'} {abs(results[best_name]['cv_acc_mean'] - 0.9734)*100:+.2f}%
    """))

    # SECTION 0 — FEATURE VECTOR
    h1("SECTION 0 — FEATURE VECTOR  (3077 dimensions)")
    lines.append(textwrap.dedent(f"""
  ┌──────────────────────┬────────┬──────────────────────────────────────┐
  │ Component            │  Dims  │ Source                               │
  ├──────────────────────┼────────┼──────────────────────────────────────┤
  │ DINOv2 descriptor    │  3072  │ Experiment 0 cache  (unchanged)      │
  │   CLS token          │   768  │ Global page identity                 │
  │   patch_mean         │   768  │ Average visual content               │
  │   patch_std          │   768  │ Visual variance                      │
  │   patch_max          │   768  │ Most salient region                  │
  ├──────────────────────┼────────┼──────────────────────────────────────┤
  │ Pixel statistics     │     5  │ Extracted fresh  (self-contained)    │
  │   mean_brightness    │     1  │ Avg pixel intensity / 255            │
  │   colour_variance    │     1  │ Std dev all pixels / 255             │
  │   edge_density       │     1  │ Canny edges / total pixels           │
  │   whitespace_ratio   │     1  │ Pixels > 240 brightness / total      │
  │   contrast           │     1  │ Grayscale std dev / 255              │
  ├──────────────────────┼────────┼──────────────────────────────────────┤
  │ TOTAL                │  3077  │                                      │
  └──────────────────────┴────────┴──────────────────────────────────────┘

  Pixel feature statistics (mean across all images):
  {'Feature':<22} {'Phishing mean':>14} {'Benign mean':>12} {'Difference':>12}
  {'─'*22} {'─'*14} {'─'*12} {'─'*12}"""))

    n_half = len(y) // 2
    for i, name in enumerate(PIXEL_FEATURE_NAMES):
        ph_mean = pixel_stats[:n_half, i].mean()
        be_mean = pixel_stats[n_half:, i].mean()
        diff    = ph_mean - be_mean
        sign    = "↑ phishing" if diff > 0 else "↑ benign"
        lines.append(f"  {name:<22} {ph_mean:>14.4f} {be_mean:>12.4f}"
                     f" {diff:>+12.4f}  {sign}")

    # SECTION 1 — ACCURACY RESULTS
    h1("SECTION 1 — ACCURACY RESULTS  ← KEY OUTPUT")
    lines.append("")
    lines.append(f"  {'Model':<22} {'Exp0 CV':>9} {'Exp1 CV':>9}"
                 f" {'Δ Acc':>9} {'H/O F1':>9}")
    lines.append(f"  {'─'*22} {'─'*9} {'─'*9} {'─'*9} {'─'*9}")
    for name, r in results.items():
        exp0_cv = EXP0_RESULTS.get(name, {}).get("cv_acc", 0)
        delta   = r["cv_acc_mean"] - exp0_cv
        sign    = "▲" if delta > 0 else "▼"
        marker  = "  ◄ BEST" if name == best_name else ""
        lines.append(
            f"  {name:<22} {exp0_cv:>9.4f} {r['cv_acc_mean']:>9.4f}"
            f" {sign}{abs(delta)*100:>7.2f}% {r['f1']:>9.4f}{marker}"
        )

    for name, r in results.items():
        h2(f"{name}{'  ← BEST' if name==best_name else ''}")
        n_test = r["tp"]+r["tn"]+r["fp"]+r["fn"]
        catch  = r["tp"]/(r["tp"]+r["fn"]) if (r["tp"]+r["fn"]) > 0 else 0
        alarm  = r["fp"]/(r["fp"]+r["tn"]) if (r["fp"]+r["tn"]) > 0 else 0
        exp0   = EXP0_RESULTS.get(name, {})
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
        lines.append(f"    │  vs Experiment 0 baseline                            │")
        delta_a = r['cv_acc_mean'] - exp0.get('cv_acc', 0)
        delta_f = r['f1'] - exp0.get('f1', 0)
        lines.append(f"    │  Δ CV Accuracy : {'▲' if delta_a>0 else '▼'} {abs(delta_a)*100:+.3f}%                           │")
        lines.append(f"    │  Δ F1 Score    : {'▲' if delta_f>0 else '▼'} {abs(delta_f):+.4f}                            │")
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

    # SECTION 2 — INTERPRETATION
    h1("SECTION 2 — INTERPRETATION")
    best = results[best_name]
    exp0_best_cv = EXP0_RESULTS["XGBoost"]["cv_acc"]
    delta_best   = best["cv_acc_mean"] - exp0_best_cv
    lines.append(textwrap.dedent(f"""
  OVERALL RESULT
  ──────────────
  Best classifier  : {best_name}
  Exp 1 CV Accuracy: {best['cv_acc_mean']*100:.2f}% ± {best['cv_acc_std']*100:.2f}%
  Exp 0 CV Accuracy: {exp0_best_cv*100:.2f}% ± 0.10%  (XGBoost baseline)
  Delta            : {'▲' if delta_best > 0 else '▼'} {abs(delta_best)*100:+.3f}%

  WHAT THE PIXEL FEATURES CONTRIBUTED
  ─────────────────────────────────────
  The 5 pixel statistics add explicit measurements of visual simplicity:

  mean_brightness  — phishing pages tend to use white/light backgrounds.
                     A bright page with no logo and a centred login form
                     is a classic phishing template.

  colour_variance  — legitimate pages have rich colour palettes (banners,
                     images, coloured buttons).  Phishing kits are often
                     monochromatic copies.

  edge_density     — legitimate pages have many UI elements, text blocks,
                     and images — all producing edges.  Phishing pages
                     are sparse.

  whitespace_ratio — directly measures how empty the page is.  High
                     whitespace = minimal content = phishing template signal.

  contrast         — similar to colour_variance but on the grayscale channel.
                     Low contrast = flat, uniform appearance.

  WHAT COMES NEXT
  ───────────────
  Visual Exp 2: DINOv2 + pixel stats + pixel comparison vs brand reference
                (needs targetlist.zip — 181 brand reference screenshots)
                Feature vector: 3077 + 4 comparison scores = 3081-d

  Visual Exp 3: Fine-tune DINOv2 on Phishpedia
                (overnight run — trains the backbone itself)
    """))

    h1("END OF VISUAL EXPERIMENT 1 REPORT")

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
    print("  VISUAL EXPERIMENT 1  —  DINOv2 + Pixel Statistics (3077-d)")
    print("="*70)
    print(f"  Exp 0 cache  : {EXP0_CACHE}")
    print(f"  Exp 1 cache  : {EXP1_CACHE}")
    print(f"  Report       : {REPORT_PATH}")
    print(f"  Baseline     : XGBoost 97.34% CV  (Exp 0)")

    # 0 — load Exp 0 features + paths
    X0, y, paths = load_exp0_and_paths()

    # 1 — extract pixel stats
    pixel_stats = extract_pixel_stats(paths)

    # 2 — combine
    X = combine_features(X0, pixel_stats)

    # 3 — train + evaluate
    results = train_and_evaluate(X, y)

    # 4 — report
    write_report(results, X, y, pixel_stats)

    # final summary
    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 1 COMPLETE")
    print("  ─────────────────────────────────────────────────────────────────")
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])
    exp0_best = EXP0_RESULTS["XGBoost"]["cv_acc"]
    print(f"  Feature vector : 3077-d  (3072 DINOv2 + 5 pixel stats)")
    print(f"  Samples        : {len(y):,}")
    print()
    for name, r in results.items():
        exp0_cv = EXP0_RESULTS.get(name, {}).get("cv_acc", 0)
        delta   = r["cv_acc_mean"] - exp0_cv
        sign    = "▲" if delta > 0 else "▼"
        marker  = "  ◄ BEST" if name == best_name else ""
        print(f"  {name:<24}  CV={r['cv_acc_mean']:.4f}  "
              f"F1={r['f1']:.4f}  {sign}{abs(delta)*100:.2f}% vs Exp0{marker}")
    print(f"\n  Overall vs Exp 0 best (XGBoost 97.34%):")
    best = results[best_name]
    delta_overall = best["cv_acc_mean"] - exp0_best
    print(f"  {'▲' if delta_overall > 0 else '▼'} {abs(delta_overall)*100:+.3f}%  →  "
          f"{best['cv_acc_mean']*100:.2f}%")
    print("  ─────────────────────────────────────────────────────────────────")
    print(f"  Report : {REPORT_PATH}")
    print(f"  Cache  : {EXP1_CACHE}")
    print("="*70)


if __name__ == "__main__":
    main()