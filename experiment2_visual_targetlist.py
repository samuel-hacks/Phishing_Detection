"""
VISUAL EXPERIMENT 2  —  DINOv2 + Pixel Stats + Reference Scores (3081-d)
Phishpedia + Targetlist (181 brands)

STRUCTURE — mirrors Experiment 0 exactly:
  Step 0: load/build all features (DINOv2 + pixel stats + ref scores)
  Step 1: FREE torch/MPS completely before any classifier runs
  Step 2: train LR, RF, ET, XGBoost — all inline, no subprocess
  Step 3: write report

KEY INSIGHT from Experiment 0 reference code:
  XGBoost works fine when torch is NOT imported during training.
  Experiment 0 loads features from cache → torch never runs → XGBoost OK.
  This script does the same: all DINOv2 work happens in Step 0,
  torch is explicitly deleted and MPS cleared before Step 2,
  then XGBoost trains exactly like Experiment 0.

BASELINES
  Exp 0 XGBoost: 97.34%  (3072-d)
  Exp 1 XGBoost: 97.45%  (3077-d + pixel stats)

RUN
  python experiment2_visual_targetlist.py
"""

import warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)

# ── XGBoost imported at top just like Experiment 0 ───────────────────────────
from xgboost import XGBClassifier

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

# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT      = Path(__file__).parent
PHISH_DIR      = REPO_ROOT / "phish_sample_30k"
BENIGN_DIR     = REPO_ROOT / "benign_sample_30k"
TARGETLIST_DIR = REPO_ROOT / "targetlist_fit_copy_half_rename"
EXP1_CACHE     = REPO_ROOT / "visual_exp1_features.npz"
REF_EMB_CACHE  = REPO_ROOT / "visual_exp2_ref_embeddings.npz"
REF_SCR_CACHE  = REPO_ROOT / "visual_exp2_ref_scores.npz"
FEATURES_CACHE = REPO_ROOT / "visual_exp2_features.npz"
REPORT_PATH    = REPO_ROOT / "visual_experiment_2_report.txt"
DINOV2_MODEL   = "facebook/dinov2-base"

ALL_BASELINES = {
    "Logistic Regression": {"exp0": 0.9375, "exp1": 0.9411},
    "Random Forest":       {"exp0": 0.9625, "exp1": 0.9633},
    "Extra Trees":         {"exp0": 0.9635, "exp1": 0.9642},
    "XGBoost":             {"exp0": 0.9734, "exp1": 0.9745},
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
# STEP 0A — LOAD EXP 1 FEATURES + RECONSTRUCT PATHS
# ═════════════════════════════════════════════════════════════════════════════

def load_exp1_and_paths() -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    hdr("STEP 0A — LOADING EXP 1 FEATURES  (3077-d)")

    if not EXP1_CACHE.exists():
        print(f"  [ERROR] {EXP1_CACHE} not found.")
        print("  Run experiment1_visual_pixel_stats.py first.")
        sys.exit(1)

    data = np.load(str(EXP1_CACHE), allow_pickle=True)
    X1   = data["X"]
    n    = X1.shape[0] // 2
    y    = np.array([1]*n + [0]*n, dtype=np.int32)

    print(f"\n  Loaded Exp 1 features : {X1.shape}")
    print(f"  Labels : {n:,} phishing + {n:,} benign = {len(y):,} total")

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
    all_paths    = phish_paths[:n] + benign_paths[:n]

    assert len(all_paths) == len(X1), \
        f"Path count {len(all_paths)} != feature rows {len(X1)}"

    return X1, y, all_paths


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0B — BUILD 3081-d FEATURE MATRIX
#   All DINOv2 work happens here. After this function returns,
#   torch is deleted and MPS is cleared before any classifier runs.
# ═════════════════════════════════════════════════════════════════════════════

def build_full_features(X1: np.ndarray, y: np.ndarray,
                        paths: List[Path]) -> np.ndarray:
    """
    Loads or computes the 3081-d feature matrix:
      3072 DINOv2 (from Exp 1) + 5 pixel stats (from Exp 1) + 4 ref scores (new)

    All torch/DINOv2 work is contained here.
    Returns X (n, 3081) float32.
    """
    hdr("STEP 0B — BUILDING 3081-d FEATURE MATRIX")

    # check full cache first
    if FEATURES_CACHE.exists():
        data = np.load(str(FEATURES_CACHE), allow_pickle=True)
        if data["X"].shape == (len(y), 3081):
            print(f"\n  Loaded full feature cache: {data['X'].shape}")
            return data["X"]

    # need to compute reference scores — requires torch
    print("\n  Feature cache not found or wrong shape — computing reference scores.")
    print("  (torch/DINOv2 will be fully released before classifiers train)")

    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    # device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"  Device: {device}")

    step(f"Loading {DINOV2_MODEL}...")
    processor = AutoImageProcessor.from_pretrained(DINOV2_MODEL)
    model     = AutoModel.from_pretrained(DINOV2_MODEL).to(device)
    model.eval()
    print("  Model loaded.")

    # ── embed 181 brand references ────────────────────────────────────────────
    if REF_EMB_CACHE.exists():
        emb      = np.load(str(REF_EMB_CACHE), allow_pickle=True)
        ref_patches = emb["ref_patches"]
        brand_names = list(emb["brand_names"])
        print(f"\n  Loaded cached ref embeddings: {len(brand_names)} brands")
    else:
        if not TARGETLIST_DIR.exists():
            print(f"  [ERROR] Targetlist not found: {TARGETLIST_DIR}")
            sys.exit(1)

        brand_dirs  = sorted(d for d in TARGETLIST_DIR.iterdir() if d.is_dir())
        brand_names = []
        patch_list  = []

        step(f"Embedding {len(brand_dirs)} brand references...")
        for idx, bd in enumerate(brand_dirs, 1):
            ref_img = None
            for c in ["homepage.png", "0.png", "1.png"]:
                p = bd / c
                if p.exists():
                    ref_img = p; break
            if ref_img is None:
                pngs = sorted(bd.glob("*.png"))
                if pngs: ref_img = pngs[0]
            if ref_img is None:
                continue
            try:
                img = Image.open(ref_img).convert("RGB")
                with torch.no_grad():
                    inp = processor(images=img, return_tensors="pt").to(device)
                    out = model(**inp)
                    patches = out.last_hidden_state[:, 1:, :].squeeze(0).cpu().numpy()
                patch_list.append(patches)
                brand_names.append(bd.name)
                print(f"  [{idx:>3}/{len(brand_dirs)}] {bd.name[:40]}", end="\r")
            except Exception as e:
                print(f"  [{idx:>3}] SKIP {bd.name}: {e}")

        ref_patches = np.array(patch_list, dtype=np.float32)
        np.savez_compressed(str(REF_EMB_CACHE),
                            ref_patches=ref_patches,
                            brand_names=np.array(brand_names))
        print(f"\n  Embedded {len(brand_names)} brands → cached")

    # ── compute reference scores for all screenshots ──────────────────────────
    if REF_SCR_CACHE.exists():
        sc_data = np.load(str(REF_SCR_CACHE), allow_pickle=True)
        if sc_data["ref_scores"].shape[0] == len(paths):
            ref_scores = sc_data["ref_scores"]
            print(f"  Loaded cached ref scores: {ref_scores.shape}")
        else:
            ref_scores = None
    else:
        ref_scores = None

    if ref_scores is None:
        step(f"Computing reference scores for {len(paths):,} screenshots...")
        ref_patch_t = torch.tensor(ref_patches, dtype=torch.float32).to(device)

        # brand ref image paths for pixel comparison
        ref_img_paths = {}
        for brand in brand_names:
            bd = TARGETLIST_DIR / brand
            for c in ["homepage.png", "0.png", "1.png"]:
                p = bd / c
                if p.exists():
                    ref_img_paths[brand] = str(p); break

        scores_list = []
        for idx, img_path in enumerate(paths):
            try:
                img = Image.open(img_path).convert("RGB")
                with torch.no_grad():
                    inp  = processor(images=img, return_tensors="pt").to(device)
                    out  = model(**inp)
                    patches = out.last_hidden_state[:, 1:, :].squeeze(0)

                patch_mean  = patches.mean(dim=0)
                ref_means   = ref_patch_t.mean(dim=1)
                region_sims = F.cosine_similarity(
                    patch_mean.unsqueeze(0), ref_means, dim=1).cpu().numpy()
                region_sims = (region_sims + 1) / 2

                top5 = np.argsort(region_sims)[-5:][::-1]
                pixel_sims = np.zeros(len(brand_names))
                for bi in top5:
                    brand = brand_names[bi]
                    if brand in ref_img_paths:
                        pixel_sims[bi] = _pixel_sim(str(img_path),
                                                     ref_img_paths[brand])

                combined = 0.7 * region_sims + 0.3 * pixel_sims
                best     = int(np.argmax(combined))
                scores_list.append([float(region_sims[best]),
                                     float(pixel_sims[best]),
                                     float(combined[best]),
                                     best / max(len(brand_names)-1, 1)])
            except Exception:
                scores_list.append([0.0, 0.0, 0.0, 0.0])

            if (idx+1) % 100 == 0:
                print(f"  [{idx+1:>6}/{len(paths)}  {(idx+1)/len(paths)*100:5.1f}%]",
                      end="\r")
            if device.type == "mps" and (idx+1) % 500 == 0:
                torch.mps.empty_cache()
            if (idx+1) % 2000 == 0:
                np.save(str(REF_SCR_CACHE)+f".partial_{idx+1}.npy",
                        np.array(scores_list, dtype=np.float32))

        print(f"  [{len(paths)}/{len(paths)}  100.0%]        ")
        ref_scores = np.array(scores_list, dtype=np.float32)
        np.savez_compressed(str(REF_SCR_CACHE), ref_scores=ref_scores)
        print(f"  Ref scores cached → {REF_SCR_CACHE}")

    # ── FREE torch/MPS before returning ──────────────────────────────────────
    step("Freeing DINOv2 model and MPS memory before classifier training...")
    del model, processor
    import gc
    if device.type == "mps":
        torch.mps.empty_cache()
        torch.mps.synchronize()
    gc.collect()
    del torch, F
    gc.collect()
    print("  torch fully released — XGBoost will train in clean memory state")

    # ── assemble 3081-d matrix ────────────────────────────────────────────────
    X = np.concatenate([X1, ref_scores], axis=1).astype(np.float32)
    print(f"\n  Final feature matrix: {X.shape}")
    print(f"    Exp1 features  : {X1.shape[1]}")
    print(f"    Ref scores     : {ref_scores.shape[1]}")
    print(f"    Total          : {X.shape[1]}")

    # ref score statistics
    n_half = len(y) // 2
    names  = ["best_region_sim","best_pixel_sim",
               "best_combined","best_brand_idx"]
    print(f"\n  {'Feature':<22} {'Phishing':>10} {'Benign':>10} {'Diff':>10}")
    print(f"  {'─'*54}")
    for i, nm in enumerate(names):
        ph = ref_scores[:n_half, i].mean()
        be = ref_scores[n_half:, i].mean()
        print(f"  {nm:<22} {ph:>10.4f} {be:>10.4f} {ph-be:>+10.4f}")

    np.savez_compressed(str(FEATURES_CACHE), X=X, y=y)
    print(f"\n  Full feature cache saved → {FEATURES_CACHE}")

    return X


def _pixel_sim(p1: str, p2: str) -> float:
    try:
        i1 = cv2.imread(p1); i2 = cv2.imread(p2)
        if i1 is None or i2 is None: return 0.0
        i1 = cv2.resize(i1,(224,224)); i2 = cv2.resize(i2,(224,224))
        mse = np.mean((i1.astype(float)-i2.astype(float))**2)
        nm  = 1.0 - min(mse/255.0**2, 1.0)
        g1  = cv2.cvtColor(i1,cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2  = cv2.cvtColor(i2,cv2.COLOR_BGR2GRAY).astype(np.float32)
        mu1 = cv2.GaussianBlur(g1,(11,11),1.5)
        mu2 = cv2.GaussianBlur(g2,(11,11),1.5)
        s1  = cv2.GaussianBlur(g1**2,(11,11),1.5)-mu1**2
        s2  = cv2.GaussianBlur(g2**2,(11,11),1.5)-mu2**2
        s12 = cv2.GaussianBlur(g1*g2,(11,11),1.5)-mu1*mu2
        C1,C2 = (0.01*255)**2,(0.03*255)**2
        ssim = float(np.clip(np.mean(((2*mu1*mu2+C1)*(2*s12+C2))/
                                     ((mu1**2+mu2**2+C1)*(s1+s2+C2))),0,1))
        h1 = cv2.normalize(cv2.calcHist([i1],[0,1,2],None,[8,8,8],
                           [0,256]*3),None).flatten()
        h2 = cv2.normalize(cv2.calcHist([i2],[0,1,2],None,[8,8,8],
                           [0,256]*3),None).flatten()
        hist = float(max(0.0,cv2.compareHist(h1,h2,cv2.HISTCMP_CORREL)))
        return (nm+ssim+hist)/3.0
    except:
        return 0.0


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — TRAIN + EVALUATE  (identical to Experiment 0)
#   torch has been fully deleted before this runs.
#   XGBoost config is EXACTLY what worked in Experiment 0.
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(X: np.ndarray, y: np.ndarray) -> Dict:
    hdr("STEP 1 — TRAINING CLASSIFIERS  (LR · RF · ET · XGBoost)")

    print(f"\n  Samples  : {len(y):,}  |  phishing={int(y.sum()):,}  benign={int((y==0).sum()):,}")
    print(f"  Features : {X.shape[1]}  (3072 DINOv2 + 5 pixel + 4 ref = 3081)")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"  Train    : {len(y_tr):,}  |  Test : {len(y_te):,}")

    scaler   = StandardScaler()
    X_tr_sc  = scaler.fit_transform(X_tr)
    X_te_sc  = scaler.transform(X_te)
    X_all_sc = scaler.transform(X)

    # ── EXACT same config as Experiment 0 which ran XGBoost successfully ──────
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
            device="cpu",
            random_state=RANDOM_SEED,
            eval_metric="logloss",
            verbosity=0,
            n_jobs=-1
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

        step("  Running 5-fold CV...")
        cv_acc = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="accuracy")
        cv_f1  = cross_val_score(clf, X_all_sc, y, cv=cv, scoring="f1")

        e0 = ALL_BASELINES.get(name, {}).get("exp0", 0)
        e1 = ALL_BASELINES.get(name, {}).get("exp1", 0)
        d0 = cv_acc.mean() - e0
        d1 = cv_acc.mean() - e1

        results[name] = {
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
            "tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "cv_acc_mean": cv_acc.mean(), "cv_acc_std": cv_acc.std(),
            "cv_f1_mean":  cv_f1.mean(),  "cv_f1_std":  cv_f1.std(),
            "train_time":  train_time,
            "delta_exp0":  d0, "delta_exp1": d1,
            "clf_report":  classification_report(
                               y_te, y_pred, target_names=["benign","phishing"])
        }

        catch = tp/(tp+fn) if (tp+fn) > 0 else 0
        print(f"\n  ┌─ {name} {'─'*(46-len(name))}┐")
        print(f"  │  Accuracy   : {acc:.4f}  ({acc*100:.2f}%)                    │")
        print(f"  │  Precision  : {prec:.4f}                                   │")
        print(f"  │  Recall     : {rec:.4f}                                   │")
        print(f"  │  F1 Score   : {f1:.4f}                                   │")
        print(f"  │  CV Accuracy: {cv_acc.mean():.4f} ± {cv_acc.std():.4f}                 │")
        print(f"  │  CV F1      : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}                 │")
        print(f"  │  vs Exp 0   : {'▲' if d0>0 else '▼'} {abs(d0)*100:+.3f}%   vs Exp 1: {'▲' if d1>0 else '▼'} {abs(d1)*100:+.3f}%   │")
        print(f"  │  TP={tp:>4}  TN={tn:>4}  FP={fp:>4}  FN={fn:>4}              │")
        print(f"  │  Catch rate : {catch:.1%}   Train: {train_time:.1f}s                  │")
        print(f"  └{'─'*50}┘")

    print("\n\n  ── PROGRESSION: Exp 0 → Exp 1 → Exp 2 ────────────────────────")
    print(f"  {'Model':<22} {'Exp0':>8} {'Exp1':>8} {'Exp2':>8} {'Δ E0→E2':>10}")
    print(f"  {'─'*22} {'─'*8} {'─'*8} {'─'*8} {'─'*10}")
    best = max(results, key=lambda k: results[k]["cv_acc_mean"])
    for name, r in results.items():
        e0 = ALL_BASELINES.get(name,{}).get("exp0",0)
        e1 = ALL_BASELINES.get(name,{}).get("exp1",0)
        d  = r["cv_acc_mean"] - e0
        m  = "  ◄ BEST" if name == best else ""
        print(f"  {name:<22} {e0:>8.4f} {e1:>8.4f} "
              f"{r['cv_acc_mean']:>8.4f} {'▲' if d>0 else '▼'}{abs(d)*100:>7.3f}%{m}")

    return results


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(results: Dict, X: np.ndarray, y: np.ndarray):
    hdr("STEP 2 — WRITING REPORT")

    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])

    def h1(t): lines.extend(["","="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])

    lines += ["="*70,
              "  VISUAL EXPERIMENT 2 — ACCURACY REPORT",
              "  Method  : DINOv2 3072 + Pixel Stats 5 + Ref Scores 4 = 3081-d",
              "  Case 1  : Spair = 0.7×Sregion + 0.3×Spix vs 181 brand refs",
              "  Models  : LR · RF · ET · XGBoost (device=cpu, n_jobs=-1)",
              f"  Generated: {now}", "="*70]

    best = results[best_name]
    lines.append(textwrap.dedent(f"""
  PROGRESSION
  -----------
  Exp 0  (3072-d DINOv2 only)       : XGBoost CV 97.34%
  Exp 1  (3077-d + pixel stats)     : XGBoost CV 97.45%  (+0.11%)
  Exp 2  (3081-d + ref scores)      : {best_name} CV {best['cv_acc_mean']*100:.2f}%
    """))

    h1("SECTION 0 — FEATURE VECTOR  (3081 dimensions)")
    lines.append(textwrap.dedent(f"""
  ┌──────────────────────┬──────┬─────────────────────────────────────────┐
  │ DINOv2 descriptor    │ 3072 │ Exp 0 cache (CLS+mean+std+max)          │
  │ Pixel statistics     │    5 │ Exp 1 (brightness/variance/edge/ws/cont)│
  │ Reference scores(NEW)│    4 │ Targetlist 181 brands                   │
  │   best_region_sim    │    1 │ DINOv2 patch cosine vs best brand       │
  │   best_pixel_sim     │    1 │ (MSE+SSIM+hist)/3 vs best brand         │
  │   best_combined      │    1 │ Spair = 0.7×region + 0.3×pixel         │
  │   best_brand_idx     │    1 │ Which brand matched (0-1 normalised)    │
  │ TOTAL                │ 3081 │                                         │
  └──────────────────────┴──────┴─────────────────────────────────────────┘

  Feature matrix: {X.shape[0]:,} × {X.shape[1]}
  Phishing: {int(y.sum()):,}  |  Benign: {int((y==0).sum()):,}
    """))

    h1("SECTION 1 — ACCURACY RESULTS  ← KEY OUTPUT")
    lines.append("")
    lines.append(f"  {'Model':<22} {'Exp0 CV':>9} {'Exp1 CV':>9}"
                 f" {'Exp2 CV':>9} {'Δ E0→E2':>10} {'H/O F1':>8}")
    lines.append(f"  {'─'*22} {'─'*9} {'─'*9} {'─'*9} {'─'*10} {'─'*8}")
    for name, r in results.items():
        e0 = ALL_BASELINES.get(name,{}).get("exp0",0)
        e1 = ALL_BASELINES.get(name,{}).get("exp1",0)
        d  = r["cv_acc_mean"] - e0
        m  = "  ◄ BEST" if name == best_name else ""
        lines.append(
            f"  {name:<22} {e0:>9.4f} {e1:>9.4f} {r['cv_acc_mean']:>9.4f}"
            f" {'▲' if d>0 else '▼'}{abs(d)*100:>8.3f}% {r['f1']:>8.4f}{m}"
        )

    for name, r in results.items():
        h2(f"{name}{'  ← BEST' if name==best_name else ''}")
        n_test = r["tp"]+r["tn"]+r["fp"]+r["fn"]
        catch  = r["tp"]/(r["tp"]+r["fn"]) if (r["tp"]+r["fn"])>0 else 0
        alarm  = r["fp"]/(r["fp"]+r["tn"]) if (r["fp"]+r["tn"])>0 else 0
        d0 = r["delta_exp0"]; d1 = r["delta_exp1"]
        lines += ["",
            f"    ┌{'─'*54}┐",
            f"    │  Hold-out test  ({n_test:,} samples)                   │",
            f"    │  Accuracy  : {r['accuracy']:.4f}  ({r['accuracy']*100:.2f}%)                  │",
            f"    │  Precision : {r['precision']:.4f}                                 │",
            f"    │  Recall    : {r['recall']:.4f}                                 │",
            f"    │  F1 Score  : {r['f1']:.4f}                                 │",
            f"    ├{'─'*54}┤",
            f"    │  5-Fold Cross Validation                              │",
            f"    │  CV Accuracy: {r['cv_acc_mean']:.4f} ± {r['cv_acc_std']:.4f}                     │",
            f"    │  CV F1     : {r['cv_f1_mean']:.4f} ± {r['cv_f1_std']:.4f}                     │",
            f"    ├{'─'*54}┤",
            f"    │  vs Exp 0: {'▲' if d0>0 else '▼'} {abs(d0)*100:+.3f}%   vs Exp 1: {'▲' if d1>0 else '▼'} {abs(d1)*100:+.3f}%              │",
            f"    ├{'─'*54}┤",
            f"    │  TP={r['tp']:>5}  TN={r['tn']:>5}  FP={r['fp']:>5}  FN={r['fn']:>5}   │",
            f"    │  Phishing catch rate: {catch:.1%}  False alarm: {alarm:.1%}  │",
            f"    │  Train time: {r['train_time']:.1f}s                                  │",
            f"    └{'─'*54}┘", "",
            "    Full classification report:"]
        for l in r["clf_report"].split("\n"):
            lines.append(f"      {l}")

    h1("SECTION 2 — INTERPRETATION")
    d0 = best["cv_acc_mean"] - 0.9734
    d1 = best["cv_acc_mean"] - 0.9745
    lines.append(textwrap.dedent(f"""
  Best classifier  : {best_name}
  Exp 2 CV Accuracy: {best['cv_acc_mean']*100:.2f}% ± {best['cv_acc_std']*100:.2f}%
  vs Exp 0 (3072-d): {'▲' if d0>0 else '▼'} {abs(d0)*100:+.3f}%
  vs Exp 1 (3077-d): {'▲' if d1>0 else '▼'} {abs(d1)*100:+.3f}%

  The reference scores add brand-awareness: each screenshot is compared
  against 181 known brand references using Spair = 0.7×Sregion + 0.3×Spix.
  If phishing pages score higher on best_combined, it confirms they
  visually impersonate known brands — the core Case 1 signal.

  Next: Visual Exp 3 — fine-tune DINOv2 on Phishpedia (overnight run).
    """))

    h1("END OF VISUAL EXPERIMENT 2 REPORT")

    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write("\n".join(lines))
    print(f"  Report written → {REPORT_PATH}")


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 2  —  3081-d (DINOv2 + Pixel + Reference)")
    print("="*70)
    print(f"  Exp1 cache    : {EXP1_CACHE}")
    print(f"  Features cache: {FEATURES_CACHE}")
    print(f"  Report        : {REPORT_PATH}")
    print(f"  XGBoost       : device=cpu, n_jobs=-1  (same as Exp 0)")

    # 0A — load exp1 features + paths
    X1, y, paths = load_exp1_and_paths()

    # 0B — build 3081-d matrix  (all torch work here, freed before classifiers)
    X = build_full_features(X1, y, paths)

    # 1 — train + evaluate  (torch is gone, XGBoost runs clean like Exp 0)
    results = train_and_evaluate(X, y)

    # 2 — report
    write_report(results, X, y)

    print()
    print("="*70)
    print("  VISUAL EXPERIMENT 2 COMPLETE")
    print("  ─────────────────────────────────────────────────────────────────")
    best_name = max(results, key=lambda k: results[k]["cv_acc_mean"])
    for name, r in results.items():
        e0 = ALL_BASELINES.get(name,{}).get("exp0",0)
        d  = r["cv_acc_mean"] - e0
        m  = "  ◄ BEST" if name == best_name else ""
        print(f"  {name:<24}  CV={r['cv_acc_mean']:.4f}  "
              f"F1={r['f1']:.4f}  {'▲' if d>0 else '▼'}{abs(d)*100:.3f}% vs Exp0{m}")
    print(f"  Report : {REPORT_PATH}")
    print("="*70)


if __name__ == "__main__":
    main()