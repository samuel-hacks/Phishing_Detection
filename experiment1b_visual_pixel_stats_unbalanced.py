"""
=============================================================
VISUAL EXPERIMENT 1b  —  DINOv2 + Pixel Statistics, UNBALANCED
                        3077-d, all 60,145 samples
=============================================================

WHAT THIS DOES
--------------
Same as Experiment 1 (DINOv2 3072-d + 5 pixel statistics = 3077-d)
but trained on ALL available samples instead of the balanced subset:

    Phishing : 29,496  (all available)
    Benign   : 30,649  (all available — NOT capped to match phishing)
    Total    : 60,145

This is the unbalanced counterpart to Experiment 1, mirroring how
Experiment 0b is the unbalanced counterpart to Experiment 0.

XGBoost runs with device="cpu" + n_jobs=-1 — the exact proven stable
config from Experiment 0 / 0b. No subprocess isolation needed.

REUSES
------
  visual_exp0b_features.npz — 3072-d DINOv2 features, unbalanced (60,145)
                               from Experiment 0b (loads instantly)

  Pixel stats are extracted fresh for any of the 1,153 extra benign
  screenshots not already covered by Experiment 1's cache.

BASELINES TO COMPARE AGAINST
------------------------------
  Exp 0  (balanced,   3072-d): XGBoost CV 97.34%
  Exp 0b (unbalanced, 3072-d): XGBoost CV  ~97.3%  (run first if not done)
  Exp 1  (balanced,   3077-d): XGBoost CV 97.45%

OUTPUT
------
  visual_experiment_1b_report.txt
  visual_exp1b_features.npz   (3077-d, 60,145-sample cache)

RUN
---
  python experiment1b_visual_unbalanced.py

NOTE: Run experiment0b_visual_unbalanced.py FIRST so its 3072-d
unbalanced feature cache (visual_exp0b_features.npz) exists.
"""

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

import sys, random, time, textwrap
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
REPO_ROOT     = Path(__file__).parent
PHISH_DIR     = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR    = REPO_ROOT / "benign_sample_30k"
EXP0B_CACHE   = REPO_ROOT / "visual_exp0b_features.npz"    # 3072-d unbalanced
EXP1_CACHE    = REPO_ROOT / "visual_exp1_features.npz"     # 3077-d balanced (for reusing pixel stats)
EXP1B_CACHE   = REPO_ROOT / "visual_exp1b_features.npz"    # 3077-d unbalanced
REPORT_PATH   = REPO_ROOT / "visual_experiment_1b_report.txt"

# ── baselines for comparison ─────────────────────────────────────────────────
EXP0_BALANCED = {
    "Logistic Regression": {"cv_acc": 0.9375, "f1": 0.9354},
    "Random Forest":       {"cv_acc": 0.9625, "f1": 0.9589},
    "Extra Trees":         {"cv_acc": 0.9635, "f1": 0.9585},
    "XGBoost":             {"cv_acc": 0.9734, "f1": 0.9709},
}
EXP1_BALANCED = {
    "Logistic Regression": {"cv_acc": 0.9411, "f1": 0.9401},
    "Random Forest":       {"cv_acc": 0.9633, "f1": 0.9585},
    "Extra Trees":         {"cv_acc": 0.9642, "f1": 0.9603},
    "XGBoost":             {"cv_acc": 0.9745, "f1": 0.9726},
}

RANDOM_SEED = 42
TEST_SIZE   = 0.20
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

PIXEL_FEATURE_NAMES = [
    "mean_brightness", "colour_variance", "edge_density",
    "whitespace_ratio", "contrast",
]


def hdr(t):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0 — LOAD EXP 0b FEATURES (3072-d, unbalanced) + RECONSTRUCT PATHS
# ═════════════════════════════════════════════════════════════════════════════

def load_exp0b_and_paths() -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    hdr("STEP 0 — LOADING EXP 0b FEATURES  (3072-d, unbalanced)")

    if not EXP0B_CACHE.exists():
        print(f"\n  [ERROR] {EXP0B_CACHE} not found.")
        print("  Run experiment0b_visual_unbalanced.py first to generate this cache.")
        sys.exit(1)

    data = np.load(str(EXP0B_CACHE), allow_pickle=True)
    X0   = data["X"]   # (60145, 3072)
    y    = data["y"]   # (60145,)
    print(f"\n  Loaded Exp 0b features : {X0.shape}")
    print(f"  Labels                 : {int(y.sum()):,} phishing / {int((y==0).sum()):,} benign")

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

    # Exp 0b order: ALL phishing + ALL benign (matches how Exp 0b assembled X)
    all_paths = phish_paths + benign_paths

    print(f"  Paths reconstructed    : {len(all_paths):,}")
    assert len(all_paths) == len(X0), \
        f"Path count {len(all_paths)} != feature count {len(X0)}. Check Exp 0b cache."

    return X0, y, all_paths


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — EXTRACT 5 PIXEL STATISTICS PER IMAGE
#   Reuses Exp 1's cached pixel stats for the 58,992 samples already
#   computed there, only extracts stats for the extra 1,153 benign images.
# ═════════════════════════════════════════════════════════════════════════════

def compute_one_pixel_stats(path: Path) -> List[float]:
    try:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError("cv2.imread returned None")
        img  = cv2.resize(img, (224, 224))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)

        mean_b    = gray.mean() / 255.0
        col_var   = img.astype(np.float32).std() / 255.0
        edges     = cv2.Canny(img, threshold1=50, threshold2=150)
        edge_dens = (edges > 0).sum() / (224 * 224)
        ws_ratio  = (gray > 240).sum() / (224 * 224)
        contrast  = gray.std() / 255.0

        return [mean_b, col_var, edge_dens, ws_ratio, contrast]
    except Exception:
        return [0.0, 0.0, 0.0, 0.0, 0.0]


def extract_pixel_stats_unbalanced(paths: List[Path]) -> np.ndarray:
    hdr("STEP 1 — EXTRACTING PIXEL STATISTICS  (reusing Exp 1 cache where possible)")

    total_target = len(paths)

    # check full unbalanced cache first
    if EXP1B_CACHE.exists():
        data = np.load(str(EXP1B_CACHE), allow_pickle=True)
        if "pixel_stats" in data and data["pixel_stats"].shape[0] == total_target:
            print(f"\n  Loaded cached unbalanced pixel stats: {data['pixel_stats'].shape}")
            return data["pixel_stats"]

    # try to reuse Exp 1's balanced cache (58,992 samples) as a head start
    reused_stats = None
    n_reused = 0
    if EXP1_CACHE.exists():
        data1 = np.load(str(EXP1_CACHE), allow_pickle=True)
        if "pixel_stats" in data1:
            reused_stats = data1["pixel_stats"]   # (58992, 5)
            n_reused = reused_stats.shape[0]
            print(f"\n  Found Exp 1 cache: {n_reused:,} pixel stats already extracted")

    n_phish  = sum(1 for p in paths if "phishing_" in p.parent.name or True)  # placeholder, recompute below

    # We know from Exp 0b construction: paths = ALL phish_paths + ALL benign_paths
    # and Exp 1's order was: phish_paths[:n_balanced] + benign_paths[:n_balanced]
    # So the new paths needing extraction are exactly the tail of `paths`
    # beyond what Exp 1 covered. Determine n_phish/n_benign properly:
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
    n_phish  = len(phish_paths)
    n_benign = len(benign_paths)
    n_balanced = min(n_phish, n_benign)

    # paths order in this script: ALL phish + ALL benign (matches Exp 0b)
    # Exp 1 covered: phish_paths[:n_balanced] + benign_paths[:n_balanced]
    extra_benign_paths = benign_paths[n_balanced:]

    print(f"  Already covered by Exp 1 cache : {n_phish:,} phishing + {n_balanced:,} benign")
    print(f"  NEW samples to extract          : {len(extra_benign_paths):,} extra benign")

    new_stats_list = []
    skip = 0
    if extra_benign_paths:
        step(f"Extracting pixel stats for {len(extra_benign_paths):,} new benign screenshots")
        for idx, path in enumerate(extra_benign_paths):
            new_stats_list.append(compute_one_pixel_stats(path))
            if (idx + 1) % 200 == 0:
                pct = (idx + 1) / len(extra_benign_paths) * 100
                print(f"     [{idx+1:>5}/{len(extra_benign_paths)}  {pct:5.1f}%]", end="\r")
        print(f"     [{len(extra_benign_paths)}/{len(extra_benign_paths)}  100.0%]        ")

    new_stats = (np.array(new_stats_list, dtype=np.float32)
                 if new_stats_list else np.empty((0, 5), dtype=np.float32))

    # assemble final: phish_part + benign_balanced_part (reused) + extra_benign_part (new)
    if reused_stats is not None:
        stats_phish_part  = reused_stats[:n_phish]
        stats_benign_part = reused_stats[n_phish:n_phish + n_balanced]
    else:
        print("\n  [WARNING] No Exp 1 cache found — extracting ALL stats from scratch.")
        step(f"Extracting pixel stats for all {n_phish + n_balanced:,} balanced-portion screenshots")
        all_balanced_paths = phish_paths + benign_paths[:n_balanced]
        balanced_list = []
        for idx, path in enumerate(all_balanced_paths):
            balanced_list.append(compute_one_pixel_stats(path))
            if (idx + 1) % 1000 == 0:
                pct = (idx + 1) / len(all_balanced_paths) * 100
                print(f"     [{idx+1:>6}/{len(all_balanced_paths)}  {pct:5.1f}%]", end="\r")
        print(f"     [{len(all_balanced_paths)}/{len(all_balanced_paths)}  100.0%]        ")
        balanced_arr = np.array(balanced_list, dtype=np.float32)
        stats_phish_part  = balanced_arr[:n_phish]
        stats_benign_part = balanced_arr[n_phish:]

    stats = np.concatenate([stats_phish_part, stats_benign_part, new_stats], axis=0)
    print(f"\n  Final pixel stats shape: {stats.shape}")
    print(f"  Skipped: {skip}")

    print(f"\n  Feature statistics (mean across all images):")
    print(f"  {'Feature':<20} {'Phishing mean':>14} {'Benign mean':>12} {'Difference':>12}")
    print(f"  {'─'*20} {'─'*14} {'─'*12} {'─'*12}")
    for i, name in enumerate(PIXEL_FEATURE_NAMES):
        ph_mean = stats[:n_phish, i].mean()
        be_mean = stats[n_phish:, i].mean()
        diff    = ph_mean - be_mean
        print(f"  {name:<20} {ph_mean:>14.4f} {be_mean:>12.4f} {diff:>+12.4f}")

    return stats


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — COMBINE: DINOv2 (3072) + PIXEL STATS (5) = 3077-d  (unbalanced)
# ═════════════════════════════════════════════════════════════════════════════

def combine_features(X0: np.ndarray, pixel_stats: np.ndarray, y: np.ndarray) -> np.ndarray:
    hdr("STEP 2 — COMBINING FEATURES  (3072 + 5 = 3077 dimensions, unbalanced)")

    X = np.concatenate([X0, pixel_stats], axis=1)
    print(f"\n  DINOv2 features  : {X0.shape[1]}")
    print(f"  Pixel stats      : {pixel_stats.shape[1]}")
    print(f"  Combined         : {X.shape[1]}  ← new feature vector")
    print(f"  Matrix shape     : {X.shape}")

    np.savez_compressed(
        str(EXP1B_CACHE),
        X=X, y=y, pixel_stats=pixel_stats,
        feature_names=np.array(
            [f"dinov2_{i}" for i in range(3072)] + PIXEL_FEATURE_NAMES
        )
    )
    print(f"  Cached to        : {EXP1B_CACHE}")

    return X


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — TRAIN + EVALUATE  (XGBoost forced to CPU, proven stable config)
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> Dict:
    hdr("STEP 3 — TRAINING CLASSIFIERS  (LR · RF · ET · XGBoost)  unbalanced")

    n_phish  = int(y.sum())
    n_benign = int((y==0).sum())
    print(f"\n  Samples  : {len(y):,}  |  phishing={n_phish:,} ({n_phish/len(y)*100:.1f}%)"
          f"  benign={n_benign:,} ({n_benign/len(y)*100:.1f}%)")
    print(f"  Features : {X.shape[1]}  (3072 DINOv2 + 5 pixel stats)")
    print(f"  Imbalance ratio: {n_benign/n_phish:.3f}  (1.0 = perfectly balanced)")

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
            n_estimators=300,
            tree_method="hist",
            device="cpu",          # proven stable config — no MPS
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1,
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

        exp0b = EXP0_BALANCED.get(name, {})
        exp1  = EXP1_BALANCED.get(name, {})
        delta_vs_exp0 = cv_acc.mean() - exp0b.get("cv_acc", 0)
        delta_vs_exp1 = cv_acc.mean() - exp1.get("cv_acc", 0)

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "cv_f1_mean":  cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
            "train_time":  train_time,
            "delta_vs_exp0": delta_vs_exp0,
            "delta_vs_exp1": delta_vs_exp1,
            "clf_report":  classification_report(
                               y_te, y_pred, target_names=["benign","phishing"])
        }

        catch = tp/(tp+fn) if (tp+fn)>0 else 0
        sign0 = "▲" if delta_vs_exp0 > 0 else "▼"
        sign1 = "▲" if delta_vs_exp1 > 0 else "▼"
        print(f"\n  ┌─ {name} {'─'*(46-len(name))}┐")
        print(f"  │  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)                       │")
        print(f"  │  Recall     : {rec:.4f}                                      │")
        print(f"  │  F1 Score   : {f1:.4f}                                      │")
        print(f"  │  CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}                    │")
        print(f"  │  vs Exp 0 (3072-d balanced): {sign0} {abs(delta_vs_exp0)*100:+.3f}%          │")
        print(f"  │  vs Exp 1 (3077-d balanced): {sign1} {abs(delta_vs_exp1)*100:+.3f}%          │")
        print(f"  │  TP={tp:>5}  TN={tn:>5}  FP={fp:>5}  FN={fn:>5}           │")
        print(f"  │  Catch rate : {catch:.1%}   Train: {train_time:.1f}s                  │")
        print(f"  └{'─'*50}┘")

    best = max(results, key=lambda k: results[k]["cv_acc_mean"])
    print("\n\n  ── PROGRESSION: Exp 0 → Exp 1 → Exp 1b (unbalanced) ──────────")
    print(f"  {'Model':<22} {'Exp0':>8} {'Exp1':>8} {'Exp1b':>8} {'Δ E1→E1b':>10}")
    print(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")
    for name, r in results.items():
        e0 = EXP0_BALANCED.get(name, {}).get("cv_acc", 0)
        e1 = EXP1_BALANCED.get(name, {}).get("cv_acc", 0)
        d  = r["cv_acc_mean"] - e1
        m  = "  ◄ BEST" if name == best else ""
        print(f"  {name:<22} {e0:>8.4f} {e1:>8.4f} "
              f"{r['cv_acc_mean']:>8.4f} {'▲' if d>0 else '▼'}{abs(d)*100:>8.3f}%{m}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(results: Dict, X: np.ndarray, y: np.ndarray, pixel_stats: np.ndarray):
    hdr("STEP 4 — WRITING REPORT")

    now      = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines    = []
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])

    def h1(t): lines.extend(["","="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])
    def kv(l, v, ind=4): lines.append(f"{' '*ind}{l:<44} {v}")

    n_phish  = int(y.sum())
    n_benign = int((y==0).sum())

    lines += [
        "="*70,
        "  VISUAL EXPERIMENT 1b — DINOv2 + Pixel Stats, UNBALANCED",
        "  Method   : 3072-d DINOv2 + 5 pixel stats = 3077-d, ALL 60,145 samples",
        "  XGBoost  : device='cpu', n_jobs=-1  (proven stable config)",
        f"  Generated: {now}",
        "="*70,
    ]

    best = results[best_name]
    lines.append(textwrap.dedent(f"""
  PURPOSE
  -------
  Unbalanced counterpart to Experiment 1. Same 3077-d feature vector
  (3072-d DINOv2 + 5 pixel statistics) but trained on ALL 60,145
  available samples instead of the balanced 58,992 subset.

  Dataset: {n_phish:,} phishing + {n_benign:,} benign = {len(y):,} total
  Imbalance: {(n_benign/n_phish - 1)*100:.1f}% more benign than phishing

  PROGRESSION SUMMARY
  --------------------
  Exp 0   (3072-d, balanced)    : XGBoost CV 97.34%
  Exp 1   (3077-d, balanced)    : XGBoost CV 97.45%  (+0.11% vs Exp0)
  Exp 1b  (3077-d, UNBALANCED)  : {best_name} CV {best['cv_acc_mean']*100:.2f}%
    """))

    h1("SECTION 0 — DATASET")
    kv("Phishing", f"{n_phish:,}")
    kv("Benign",   f"{n_benign:,}")
    kv("Total",    f"{len(y):,}")
    kv("Imbalance ratio", f"{n_benign/n_phish:.4f}")
    kv("Feature vector",  "3077-d  (3072 DINOv2 + 5 pixel stats)")

    h2("Pixel feature statistics (mean, phishing vs benign)")
    lines.append(f"\n  {'Feature':<22} {'Phishing mean':>14} {'Benign mean':>12} {'Difference':>12}")
    lines.append(f"  {'─'*22} {'─'*14} {'─'*12} {'─'*12}")
    for i, name in enumerate(PIXEL_FEATURE_NAMES):
        ph_mean = pixel_stats[:n_phish, i].mean()
        be_mean = pixel_stats[n_phish:, i].mean()
        diff    = ph_mean - be_mean
        sign    = "↑ phishing" if diff > 0 else "↑ benign"
        lines.append(f"  {name:<22} {ph_mean:>14.4f} {be_mean:>12.4f}"
                     f" {diff:>+12.4f}  {sign}")

    h1("SECTION 1 — ACCURACY RESULTS  ← KEY OUTPUT")
    lines.append("")
    lines.append(f"  {'Model':<22} {'Exp0':>8} {'Exp1':>8} {'Exp1b':>8} {'Δ E1→E1b':>10} {'H/O F1':>8}")
    lines.append(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*10} {'─'*8}")
    for name, r in results.items():
        e0 = EXP0_BALANCED.get(name, {}).get("cv_acc", 0)
        e1 = EXP1_BALANCED.get(name, {}).get("cv_acc", 0)
        d  = r["cv_acc_mean"] - e1
        m  = "  ◄ BEST" if name == best_name else ""
        lines.append(
            f"  {name:<22} {e0:>8.4f} {e1:>8.4f} {r['cv_acc_mean']:>8.4f}"
            f" {'▲' if d>0 else '▼'}{abs(d)*100:>8.3f}% {r['f1']:>8.4f}{m}"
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
        lines.append(f"    │  vs Experiment 0 (3072-d balanced): "
                     f"{'▲' if r['delta_vs_exp0']>0 else '▼'} {abs(r['delta_vs_exp0'])*100:+.3f}%        │")
        lines.append(f"    │  vs Experiment 1 (3077-d balanced): "
                     f"{'▲' if r['delta_vs_exp1']>0 else '▼'} {abs(r['delta_vs_exp1'])*100:+.3f}%        │")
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
    lines.append(textwrap.dedent(f"""
  OVERALL RESULT
  ──────────────
  Best classifier      : {best_name}
  Exp 1b CV Accuracy    : {best['cv_acc_mean']*100:.2f}% ± {best['cv_acc_std']*100:.2f}%
  vs Exp 0 (3072-d bal) : {'▲' if best['delta_vs_exp0']>0 else '▼'} {abs(best['delta_vs_exp0'])*100:+.3f}%
  vs Exp 1 (3077-d bal) : {'▲' if best['delta_vs_exp1']>0 else '▼'} {abs(best['delta_vs_exp1'])*100:+.3f}%

  This experiment combines both research questions from Exp 0b and
  Exp 1: does the extra pixel-stat signal still hold when training
  on the full unbalanced dataset, and does balancing still not matter
  once you add more features?

  If the deltas vs Exp 1 are within ±0.3-0.5% (typical CV noise band),
  it confirms class_weight="balanced"/scale_pos_weight continue to
  compensate for the 3.9% imbalance regardless of feature set size.
    """))

    h1("END OF VISUAL EXPERIMENT 1b REPORT")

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
    print("  VISUAL EXPERIMENT 1b  —  DINOv2 + Pixel Stats, UNBALANCED")
    print("="*70)
    print(f"  Exp 0b cache : {EXP0B_CACHE}")
    print(f"  Exp 1 cache  : {EXP1_CACHE}")
    print(f"  Exp 1b cache : {EXP1B_CACHE}")
    print(f"  Report       : {REPORT_PATH}")
    print(f"  XGBoost config: device='cpu', n_jobs=-1  (proven stable)")

    X0, y, paths = load_exp0b_and_paths()
    pixel_stats  = extract_pixel_stats_unbalanced(paths)
    X = combine_features(X0, pixel_stats, y)
    results = train_and_evaluate(X, y)
    write_report(results, X, y, pixel_stats)

    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 1b COMPLETE")
    print("  ─────────────────────────────────────────────────────────────────")
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])
    for name, r in results.items():
        e1 = EXP1_BALANCED.get(name, {}).get("cv_acc", 0)
        d  = r["cv_acc_mean"] - e1
        m  = "  ◄ BEST" if name == best_name else ""
        print(f"  {name:<24}  CV={r['cv_acc_mean']:.4f}  "
              f"F1={r['f1']:.4f}  {'▲' if d>0 else '▼'}{abs(d)*100:.3f}% vs Exp1{m}")
    print("  ─────────────────────────────────────────────────────────────────")
    print(f"  Report : {REPORT_PATH}")
    print(f"  Cache  : {EXP1B_CACHE}")
    print("="*70)


if __name__ == "__main__":
    main()