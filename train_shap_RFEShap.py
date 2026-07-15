"""
train_shap_RFEshap.py
=====================
Experiment 14 — Idea B: SHAP-Guided RFE + Model Comparison

PURPOSE:
    This is the improved version of Experiment 13 (Idea A).

    The key difference from Idea A:
        Idea A used XGBoost's internal GAIN SCORE to decide which feature
        to drop at each RFE step. This is biased against binary features
        (like has_ip_address, has_at_symbol) because XGBoost uses continuous
        features more often — not because they are more important.

        Idea B recomputes SHAP values at EVERY elimination step and drops
        the feature with the lowest mean |SHAP| instead. SHAP is unbiased —
        it measures actual prediction impact regardless of feature type.

    The result: Idea B is expected to keep more security-meaningful binary
    features and produce a more robust, interpretable model.

PIPELINE:
    Step 1 — Train XGBoost on all 67 features
    Step 2 — Compute SHAP values → pre-filter obvious noise (same as Idea A)
    Step 3 — SHAP-Guided RFE loop:
                 while n_features > target:
                     retrain XGBoost on remaining features
                     recompute SHAP values          ← KEY DIFFERENCE from Idea A
                     drop feature with lowest mean |SHAP|
    Step 4 — Train Path A: XGBoost on SHAP-RFE selected features
             Train Path B: FeatureMLP on SHAP-RFE selected features
    Step 5 — Compare against Experiment 11 baseline AND Experiment 13 (Idea A)
    Step 6 — GAN robustness test on both models

COMPARISON BASELINE:
    Experiment 11 (FeatureMLP 67 features): Acc=95.60%  F1=95.04%
    Experiment 13 Idea A results will also be loaded for comparison if available.

INSTALL REQUIREMENTS:
    pip install xgboost shap scikit-learn

INPUTS:
    phishphresh/multiclass_brand/data/                    <- dataset cache
    binary_phishing_adv_gan/logs/adversarial_dataset.csv  <- GAN attack data
    experiment_13_idea_a/final_metrics_summary.json       <- Idea A results (optional)

OUTPUTS:
    experiment_13_idea_b/
        step1_xgboost_baseline/
            xgboost_67feat_metrics.json
        step2_shap_prefilter/
            shap_feature_ranking.csv
            shap_prefiltered_features.json
        step3_shap_guided_rfe/
            shap_rfe_elimination_log.csv   <- SHAP score at every elimination step
            shap_rfe_selected_features.json
            shap_rfe_cv_scores.csv         <- accuracy at each feature count
        step4_path_a/
            xgboost_shapRFE_metrics.json
            xgboost_model.pkl
        step4_path_b/
            featuremlp_shapRFE_metrics.json
            featuremlp_model.pth
        final_comparison_report.txt        <- Idea B vs Idea A vs Baseline
        final_metrics_summary.json

HOW TO RUN:
    python3 train_shap_RFEshap.py
"""

# ── Standard library ────────────────────────────────────────────────────────
import os, sys, glob, json, logging
from datetime import datetime
from copy import deepcopy

# ── Scientific computing ────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# ── Machine learning ────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib

# ── XGBoost ─────────────────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: xgboost not installed.")
    print("Run: pip install xgboost")
    sys.exit(1)

# ── SHAP ────────────────────────────────────────────────────────────────────
try:
    import shap
except ImportError:
    print("ERROR: shap not installed.")
    print("Run: pip install shap")
    sys.exit(1)

# ── PyTorch ─────────────────────────────────────────────────────────────────
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "data")
ADV_CSV     = os.path.join(PROJECT_DIR, "binary_phishing_adv_gan",
                           "logs", "adversarial_dataset.csv")
IDEA_A_JSON = os.path.join(PROJECT_DIR, "experiment_13_idea_a",
                           "final_metrics_summary.json")

# Output folder — everything goes here
OUT_DIR      = os.path.join(PROJECT_DIR, "experiment_13_idea_b")
OUT_STEP1    = os.path.join(OUT_DIR, "step1_xgboost_baseline")
OUT_STEP2    = os.path.join(OUT_DIR, "step2_shap_prefilter")
OUT_STEP3    = os.path.join(OUT_DIR, "step3_shap_guided_rfe")
OUT_STEP4A   = os.path.join(OUT_DIR, "step4_path_a")
OUT_STEP4B   = os.path.join(OUT_DIR, "step4_path_b")

for d in [OUT_DIR, OUT_STEP1, OUT_STEP2, OUT_STEP3, OUT_STEP4A, OUT_STEP4B]:
    os.makedirs(d, exist_ok=True)

# ── Reproducibility — NEVER change this, must match all other experiments ───
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# ── SHAP pre-filter ──────────────────────────────────────────────────────────
SHAP_THRESHOLD   = 0.01   # drop features with mean |SHAP| below this
SHAP_SAMPLE_SIZE = 5000   # number of training samples to compute SHAP on

# ── SHAP-guided RFE settings ─────────────────────────────────────────────────
# The loop runs until it reaches TARGET_FEATURES
# At each step it recomputes SHAP and drops the lowest-scoring feature
TARGET_FEATURES  = 15    # stop when this many features remain
CV_FOLDS         = 3     # cross-validation folds at each RFE step

# ── XGBoost settings ────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":      300,
    "max_depth":         6,
    "learning_rate":     0.1,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "eval_metric":       "logloss",
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
}

# XGBoost used INSIDE the RFE loop — faster settings since it runs many times
XGB_RFE_PARAMS = {
    "n_estimators":      100,   # fewer trees = faster per iteration
    "max_depth":         6,
    "learning_rate":     0.1,
    "eval_metric":       "logloss",
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
}

# ── FeatureMLP settings ──────────────────────────────────────────────────────
HIDDEN     = [256, 128, 64]
DROPOUT    = 0.3
MLP_EPOCHS = 10           # 10 epochs — enough for comparison, faster to run
MLP_LR     = 3e-4
BATCH_SIZE = 1024         # larger batch = faster epoch on CPU

# ── Baseline from Experiment 11 ──────────────────────────────────────────────
BASELINE_EXP11 = {
    "accuracy": 0.9560,
    "f1":       0.9504,
    "recall":   0.9422,
    "roc_auc":  0.9910,
    "n_features": 67
}

# ── Device — CPU for FeatureMLP to avoid MPS memory crash on MacBook Air ────
device = torch.device("cpu")

# ══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)]
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# FeatureMLP — same architecture as every other experiment
# ══════════════════════════════════════════════════════════════════════════════
class FeatureMLP(nn.Module):
    """
    Identical to Experiments 6, 10, 11, 13.
    in_dim is flexible — set to number of selected features.
    """
    def __init__(self, in_dim: int, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout)
            ]
            prev = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 2)

    def forward(self, x):
        return self.head(self.body(x))


# ══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob, label=""):
    """Compute and log all evaluation metrics. Return as dict."""
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="binary")
    prec = precision_score(y_true, y_pred, average="binary")
    rec  = recall_score(y_true, y_pred, average="binary")
    auc  = roc_auc_score(y_true, y_prob)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    log.info(f"  [{label}]  Acc={acc:.4f}  F1={f1:.4f}  "
             f"Rec={rec:.4f}  AUC={auc:.4f}")
    return {
        "label":     label,
        "accuracy":  float(acc),
        "f1":        float(f1),
        "precision": float(prec),
        "recall":    float(rec),
        "roc_auc":   float(auc),
        "TP": int(tp), "TN": int(tn),
        "FP": int(fp), "FN": int(fn),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
    }


def get_shap_scores(model, X_sample, feature_count):
    """
    Compute mean |SHAP| per feature for a trained XGBoost model.
    Returns numpy array of shape (feature_count,).
    This is called at EVERY step of the SHAP-guided RFE loop.
    """
    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        sv = shap_values[1]   # class 1 = phishing
    else:
        sv = shap_values
    return np.abs(sv).mean(axis=0)   # shape: (feature_count,)


def train_featuremlp(X_tr, y_tr, X_te, y_te, n_features, label="FeatureMLP"):
    """Train FeatureMLP on CPU. Returns (model, metrics_dict)."""
    log.info(f"  Training {label} ({n_features} features, {MLP_EPOCHS} epochs)...")
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=BATCH_SIZE, shuffle=True
    )
    model = FeatureMLP(in_dim=n_features).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=MLP_LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=3, factor=0.5)

    for epoch in range(1, MLP_EPOCHS + 1):
        model.train()
        total_loss = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(loader)
        sched.step(avg_loss)
        log.info(f"    Epoch {epoch:02d}/{MLP_EPOCHS}  loss={avg_loss:.4f}")

    model.eval()
    preds, probs = [], []
    with torch.no_grad():
        for i in range(0, len(X_te_t), BATCH_SIZE):
            xb = X_te_t[i:i+BATCH_SIZE].to(device)
            logits = model(xb)
            p = torch.softmax(logits, dim=1)
            preds.extend(logits.argmax(1).cpu().numpy())
            probs.extend(p[:, 1].cpu().numpy())

    metrics = compute_metrics(y_te, np.array(preds), np.array(probs), label=label)
    return model, metrics


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("=" * 72)
    log.info("  Experiment 14 — Idea B: SHAP-Guided RFE")
    log.info("  train_shap_RFEshap.py")
    log.info("=" * 72)
    log.info(f"  Device      : {device}")
    log.info(f"  Random seed : {RANDOM_STATE}")
    log.info(f"  Target features after RFE: {TARGET_FEATURES}")
    log.info(f"  KEY DIFFERENCE from Idea A: SHAP recomputed at every RFE step")

    # ── Load Idea A results for comparison (if they exist) ───────────────────
    idea_a_results = None
    if os.path.exists(IDEA_A_JSON):
        with open(IDEA_A_JSON) as f:
            idea_a_results = json.load(f)
        log.info(f"  Idea A results loaded for comparison from {IDEA_A_JSON}")
    else:
        log.info("  Idea A results not found — will compare against Exp 11 only")

    # ══════════════════════════════════════════════════════════════════════════
    # DATA LOADING — identical to every other experiment
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n[DATA] Loading phishphresh dataset chunks...")

    train_chunks = sorted(glob.glob(os.path.join(DATA_DIR, "train", "chunk_*.npz")))
    test_chunks  = sorted(glob.glob(os.path.join(DATA_DIR, "test",  "chunk_*.npz")))

    if not train_chunks and not test_chunks:
        log.error(f"No chunks found in {DATA_DIR}")
        log.error("Run train_multiclass_brand.py first.")
        sys.exit(1)

    feat_parts, tgt_parts = [], []
    for chunk in tqdm(train_chunks + test_chunks, desc="  Loading"):
        d = np.load(chunk, allow_pickle=True)
        feat_parts.append(d["features"])
        tgt_parts.extend(d["targets"].tolist())

    X_all = np.vstack(feat_parts).astype(np.float32)
    y_all = np.array(
        [0 if str(t or "").strip() == "" else 1 for t in tgt_parts],
        dtype=np.int64
    )
    N_FEAT = X_all.shape[1]
    feature_names = [f"feature_{i:02d}" for i in range(N_FEAT)]

    log.info(f"  Total    : {len(X_all):,}  |  Features : {N_FEAT}")
    log.info(f"  Benign   : {(y_all==0).sum():,}  ({(y_all==0).mean()*100:.1f}%)")
    log.info(f"  Phishing : {(y_all==1).sum():,}  ({(y_all==1).mean()*100:.1f}%)")

    # Same exact split as ALL experiments
    idx = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(
        idx, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y_all
    )
    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s  = scaler.transform(X_te).astype(np.float32)
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))

    log.info(f"  Train : {len(X_tr):,}  |  Test : {len(X_te):,}")

    # SHAP sample — fixed subset of training data used at every RFE step
    rng        = np.random.RandomState(RANDOM_STATE)
    shap_idx   = rng.choice(len(X_tr_s), size=SHAP_SAMPLE_SIZE, replace=False)
    X_shap_full = X_tr_s[shap_idx]   # shape: (5000, 67) — will be sliced per step

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Train XGBoost on all 67 features
    #
    # Identical to Idea A Step 1. Gives baseline XGBoost numbers and
    # provides the first model for the SHAP pre-filter.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 1] Training XGBoost on all 67 features")
    log.info("=" * 72)

    xgb_full = XGBClassifier(**XGB_PARAMS)
    xgb_full.fit(X_tr_s, y_tr,
                 eval_set=[(X_te_s, y_te)], verbose=False)

    xgb_full_preds = xgb_full.predict(X_te_s)
    xgb_full_probs = xgb_full.predict_proba(X_te_s)[:, 1]
    step1_metrics  = compute_metrics(
        y_te, xgb_full_preds, xgb_full_probs, label="XGBoost_67_features"
    )
    step1_metrics["n_features"] = N_FEAT

    with open(os.path.join(OUT_STEP1, "xgboost_67feat_metrics.json"), "w") as f:
        json.dump(step1_metrics, f, indent=2)
    log.info(f"  Step 1 done. Saved to {OUT_STEP1}/")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — SHAP pre-filter (same as Idea A)
    #
    # Compute SHAP values on the full 67-feature model.
    # Drop features with mean |SHAP| below threshold — these are confirmed noise.
    # This makes the SHAP-guided RFE loop faster by starting with fewer features.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 2] SHAP Pre-filter (drop confirmed noise features)")
    log.info("=" * 72)
    log.info(f"  Computing SHAP on {SHAP_SAMPLE_SIZE:,} training samples...")
    log.info(f"  Threshold: {SHAP_THRESHOLD} — features below this are dropped")

    initial_shap_scores = get_shap_scores(xgb_full, X_shap_full, N_FEAT)

    shap_df = pd.DataFrame({
        "feature_index": range(N_FEAT),
        "feature_name":  feature_names,
        "mean_abs_shap": initial_shap_scores,
        "keep":          initial_shap_scores >= SHAP_THRESHOLD
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    shap_df.to_csv(
        os.path.join(OUT_STEP2, "shap_feature_ranking.csv"), index=False
    )

    # Active features — indices into the ORIGINAL 67-feature space
    active_indices  = shap_df[shap_df["keep"]]["feature_index"].tolist()
    dropped_prefilter = shap_df[~shap_df["keep"]]["feature_index"].tolist()

    prefilter_result = {
        "threshold":          SHAP_THRESHOLD,
        "original_features":  N_FEAT,
        "kept_features":      len(active_indices),
        "dropped_features":   len(dropped_prefilter),
        "kept_indices":       active_indices,
        "dropped_indices":    dropped_prefilter,
        "top_10_by_shap":     shap_df.head(10)[
            ["feature_name", "mean_abs_shap"]
        ].to_dict("records")
    }

    with open(os.path.join(OUT_STEP2, "shap_prefiltered_features.json"), "w") as f:
        json.dump(prefilter_result, f, indent=2)

    log.info(f"  Pre-filter: {N_FEAT} → {len(active_indices)} features")
    log.info(f"  Dropped {len(dropped_prefilter)} noise features")
    log.info("  Top 5 by SHAP:")
    for _, row in shap_df.head(5).iterrows():
        log.info(f"    {row['feature_name']:20s}  SHAP={row['mean_abs_shap']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — SHAP-GUIDED RFE LOOP
    #
    # THIS IS THE KEY DIFFERENCE FROM IDEA A.
    #
    # Idea A: at each step, drops the feature with lowest XGBoost GAIN SCORE
    #         Gain score is biased against binary features.
    #
    # Idea B: at each step, RECOMPUTES SHAP VALUES on the current model
    #         with only the remaining features, then drops the feature with
    #         the lowest mean |SHAP| value.
    #         SHAP is unbiased — it measures actual prediction impact.
    #
    # This means:
    #   - Binary security features (has_ip_address, is_suspicious_tld) get
    #     a fair chance — they won't be dropped just because they're binary
    #   - Feature interactions are accounted for — when one feature is
    #     removed, the importance of remaining features is re-evaluated
    #     honestly with the new model
    #
    # The loop also records cross-validated F1 at each feature count so
    # you can see exactly where accuracy starts to drop.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 3] SHAP-Guided RFE Loop")
    log.info("=" * 72)
    log.info("  KEY DIFFERENCE: SHAP recomputed at EVERY elimination step")
    log.info(f"  Starting features : {len(active_indices)}")
    log.info(f"  Target features   : {TARGET_FEATURES}")
    log.info(f"  Steps to run      : {len(active_indices) - TARGET_FEATURES}")
    log.info("  This will take several minutes — one XGBoost retrain per step")

    # Tracking variables
    current_indices   = active_indices.copy()   # original-space indices of active features
    elimination_log   = []                       # records each elimination step
    cv_score_log      = []                       # cross-val F1 at each feature count
    cv_splitter       = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )

    step_num = 0
    while len(current_indices) > TARGET_FEATURES:
        step_num += 1
        n_current = len(current_indices)

        # Slice the feature matrices to only current active features
        X_tr_current   = X_tr_s[:, current_indices]
        X_te_current   = X_te_s[:, current_indices]
        X_shap_current = X_shap_full[:, current_indices]

        # Retrain XGBoost on current feature set
        xgb_step = XGBClassifier(**XGB_RFE_PARAMS)
        xgb_step.fit(X_tr_current, y_tr, verbose=False)

        # Cross-validated F1 on current feature set
        # This tells us if we're still above the accuracy threshold
        cv_scores = cross_val_score(
            XGBClassifier(**XGB_RFE_PARAMS),
            X_tr_current, y_tr,
            cv=cv_splitter,
            scoring="f1",
            n_jobs=-1
        )
        mean_cv_f1 = float(cv_scores.mean())
        cv_score_log.append({
            "step":        step_num,
            "n_features":  n_current,
            "cv_f1_mean":  mean_cv_f1,
            "cv_f1_std":   float(cv_scores.std()),
        })

        # Recompute SHAP values on current model with current features
        # THIS IS THE KEY STEP — SHAP is recomputed, not just looked up
        shap_scores_current = get_shap_scores(xgb_step, X_shap_current, n_current)

        # Find the feature with the LOWEST mean |SHAP| — this is the one to drop
        local_drop_idx    = int(np.argmin(shap_scores_current))  # index in current list
        original_drop_idx = current_indices[local_drop_idx]       # index in original 67
        drop_shap_score   = float(shap_scores_current[local_drop_idx])
        drop_name         = feature_names[original_drop_idx]

        # Log this elimination step
        elimination_log.append({
            "step":               step_num,
            "n_features_before":  n_current,
            "dropped_feature_original_idx": original_drop_idx,
            "dropped_feature_name":         drop_name,
            "dropped_shap_score":           drop_shap_score,
            "cv_f1_before_drop":            mean_cv_f1,
            "remaining_features":           n_current - 1,
        })

        # Remove the dropped feature
        current_indices.pop(local_drop_idx)

        # Progress print every 5 steps
        if step_num % 5 == 0 or n_current - 1 == TARGET_FEATURES:
            log.info(f"  Step {step_num:3d} | {n_current} → {n_current-1} features | "
                     f"Dropped: {drop_name:20s} (SHAP={drop_shap_score:.4f}) | "
                     f"CV-F1={mean_cv_f1:.4f}")

    # After the loop — current_indices contains the final selected features
    final_selected_indices = current_indices
    n_final = len(final_selected_indices)

    log.info(f"\n  SHAP-guided RFE complete.")
    log.info(f"  Final feature count: {n_final}")
    log.info(f"  Reduction: {N_FEAT} → {len(active_indices)} → {n_final}")

    # Save elimination log
    elim_df = pd.DataFrame(elimination_log)
    elim_df.to_csv(
        os.path.join(OUT_STEP3, "shap_rfe_elimination_log.csv"), index=False
    )

    # Save CV scores
    cv_df = pd.DataFrame(cv_score_log)
    cv_df.to_csv(
        os.path.join(OUT_STEP3, "shap_rfe_cv_scores.csv"), index=False
    )

    # Save final selected features
    rfe_result = {
        "n_original_features":    N_FEAT,
        "n_after_shap_prefilter": len(active_indices),
        "n_final_selected":       n_final,
        "target_features":        TARGET_FEATURES,
        "selected_original_indices": final_selected_indices,
        "selected_feature_names":    [feature_names[i] for i in final_selected_indices],
        "shap_scores_at_selection": {
            feature_names[i]: float(initial_shap_scores[i])
            for i in final_selected_indices
        }
    }

    with open(os.path.join(OUT_STEP3, "shap_rfe_selected_features.json"), "w") as f:
        json.dump(rfe_result, f, indent=2)

    log.info("  Final selected features:")
    for i, idx in enumerate(final_selected_indices, 1):
        log.info(f"    {i:2d}. {feature_names[idx]:25s}  "
                 f"initial SHAP={initial_shap_scores[idx]:.4f}")

    # Apply final selection
    X_tr_final = X_tr_s[:, final_selected_indices]
    X_te_final = X_te_s[:, final_selected_indices]

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4A — Path A: XGBoost on SHAP-RFE selected features
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info(f"[STEP 4A] Path A: XGBoost on {n_final} SHAP-RFE features")
    log.info("=" * 72)

    xgb_final = XGBClassifier(**XGB_PARAMS)
    xgb_final.fit(X_tr_final, y_tr,
                  eval_set=[(X_te_final, y_te)], verbose=False)

    xgb_preds    = xgb_final.predict(X_te_final)
    xgb_probs    = xgb_final.predict_proba(X_te_final)[:, 1]
    step4a_metrics = compute_metrics(
        y_te, xgb_preds, xgb_probs,
        label=f"IdeaB_XGBoost_{n_final}_features"
    )
    step4a_metrics["n_features"] = n_final
    step4a_metrics["classification_report"] = classification_report(
        y_te, xgb_preds, target_names=["benign", "phishing"]
    )

    joblib.dump(xgb_final, os.path.join(OUT_STEP4A, "xgboost_model.pkl"))
    with open(os.path.join(OUT_STEP4A, "xgboost_shapRFE_metrics.json"), "w") as f:
        json.dump(step4a_metrics, f, indent=2)

    log.info(f"  Path A saved to {OUT_STEP4A}/")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4B — Path B: FeatureMLP on SHAP-RFE selected features
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info(f"[STEP 4B] Path B: FeatureMLP on {n_final} SHAP-RFE features")
    log.info("=" * 72)

    mlp_model, step4b_metrics = train_featuremlp(
        X_tr_final, y_tr, X_te_final, y_te,
        n_features=n_final,
        label=f"IdeaB_FeatureMLP_{n_final}_features"
    )
    step4b_metrics["n_features"] = n_final

    torch.save(mlp_model.state_dict(),
               os.path.join(OUT_STEP4B, "featuremlp_model.pth"))
    with open(os.path.join(OUT_STEP4B, "featuremlp_shapRFE_metrics.json"), "w") as f:
        json.dump(step4b_metrics, f, indent=2)

    log.info(f"  Path B saved to {OUT_STEP4B}/")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5 — GAN Robustness Test
    # Same test as Idea A — load adversarial_dataset.csv,
    # select only our final features, measure evasion rate.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 5] GAN Robustness Test")
    log.info("=" * 72)

    gan_results = {}

    if not os.path.exists(ADV_CSV):
        log.warning(f"  GAN dataset not found: {ADV_CSV}")
        log.warning("  Run train_binary_gan_adv.py (Experiment 8) first.")
        gan_results["status"] = "skipped — adversarial_dataset.csv not found"
    else:
        adv_df   = pd.read_csv(ADV_CSV)
        feat_cols = [c for c in adv_df.columns
                     if c not in ("label", "original_label", "url")]
        X_adv    = adv_df[feat_cols].values.astype(np.float32)

        log.info(f"  Adversarial samples: {len(X_adv):,}")

        X_adv_s = scaler.transform(X_adv).astype(np.float32)

        if X_adv_s.shape[1] >= max(final_selected_indices) + 1:
            X_adv_final = X_adv_s[:, final_selected_indices]

            # XGBoost evasion
            adv_preds_xgb = xgb_final.predict(X_adv_final)
            xgb_evasion   = float((adv_preds_xgb == 0).mean())

            # FeatureMLP evasion
            mlp_model.eval()
            with torch.no_grad():
                xb_adv = torch.tensor(X_adv_final, dtype=torch.float32)
                adv_preds_mlp = mlp_model(xb_adv).argmax(1).numpy()
            mlp_evasion = float((adv_preds_mlp == 0).mean())

            gan_results = {
                "n_adversarial_samples":     len(X_adv),
                "baseline_evasion_rate":     1.00,
                "ideaB_xgb_evasion_rate":    xgb_evasion,
                "ideaB_mlp_evasion_rate":    mlp_evasion,
                "xgb_evasion_reduction":     float(1.00 - xgb_evasion),
                "mlp_evasion_reduction":     float(1.00 - mlp_evasion),
            }

            log.info(f"  Baseline evasion (Exp 8)       : 100.00%")
            log.info(f"  Idea B XGBoost evasion rate    : {xgb_evasion*100:.2f}%")
            log.info(f"  Idea B FeatureMLP evasion rate : {mlp_evasion*100:.2f}%")
        else:
            log.warning("  Feature count mismatch in adversarial data — skipping")
            gan_results["status"] = "skipped — feature count mismatch"

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL — Comparison report: Idea B vs Idea A vs Baseline
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[FINAL] Generating comparison report")
    log.info("=" * 72)

    summary = {
        "experiment":      "14 (Idea B)",
        "script":          "train_shap_RFEshap.py",
        "description":     "SHAP-Guided RFE — SHAP recomputed at every elimination step",
        "timestamp":       datetime.now().isoformat(),
        "feature_reduction": {
            "original":              N_FEAT,
            "after_shap_prefilter":  len(active_indices),
            "after_shap_rfe":        n_final,
            "selected_names":        [feature_names[i] for i in final_selected_indices]
        },
        "baseline_exp11":          BASELINE_EXP11,
        "idea_a_results":          idea_a_results,
        "step1_xgb_67_features":   step1_metrics,
        "path_a_xgb_shapRFE":      step4a_metrics,
        "path_b_mlp_shapRFE":      step4b_metrics,
        "gan_robustness":          gan_results,
    }

    with open(os.path.join(OUT_DIR, "final_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Build readable report
    def delta(new, old):
        d = (new - old) * 100
        return f"{'+'if d>=0 else ''}{d:.2f}%"

    lines = []
    def r(t=""): lines.append(t)

    r("=" * 72)
    r("  EXPERIMENT 14 — IDEA B FINAL REPORT")
    r("  SHAP-Guided RFE (train_shap_RFEshap.py)")
    r("=" * 72)
    r()
    r("WHAT MAKES IDEA B DIFFERENT FROM IDEA A")
    r("-" * 50)
    r("  Idea A: drops feature with lowest XGBoost GAIN SCORE each step")
    r("          Gain score is biased against binary features.")
    r("  Idea B: RECOMPUTES SHAP VALUES at every elimination step")
    r("          SHAP measures actual prediction impact — no bias.")
    r("          Binary security features get a fair chance to survive.")
    r()
    r("FEATURE REDUCTION PIPELINE")
    r("-" * 50)
    r(f"  Original features          : {N_FEAT}")
    r(f"  After SHAP pre-filter      : {len(active_indices)}  "
      f"(dropped {N_FEAT - len(active_indices)} noise features)")
    r(f"  After SHAP-guided RFE      : {n_final}  "
      f"(dropped {len(active_indices) - n_final} more)")
    r(f"  Total reduction            : {N_FEAT} → {n_final}  "
      f"({(1 - n_final/N_FEAT)*100:.1f}% fewer features)")
    r()
    r("FINAL SELECTED FEATURES (in order of initial SHAP importance)")
    r("-" * 50)
    sorted_final = sorted(
        final_selected_indices,
        key=lambda i: initial_shap_scores[i],
        reverse=True
    )
    for rank, idx in enumerate(sorted_final, 1):
        r(f"  {rank:2d}. {feature_names[idx]:28s}  "
          f"SHAP={initial_shap_scores[idx]:.4f}")
    r()
    r("PERFORMANCE COMPARISON — IDEA B vs IDEA A vs BASELINE")
    r("-" * 72)
    r(f"  {'Model':<42}  {'Acc':>7}  {'F1':>7}  {'Rec':>7}  {'AUC':>7}  {'Feat':>5}")
    r("-" * 72)
    r(f"  {'Baseline — Exp11 FeatureMLP (67f)':<42}  "
      f"{BASELINE_EXP11['accuracy']:>7.4f}  {BASELINE_EXP11['f1']:>7.4f}  "
      f"{BASELINE_EXP11['recall']:>7.4f}  {BASELINE_EXP11['roc_auc']:>7.4f}  {67:>5}")

    if idea_a_results and "path_a_xgb_reduced" in idea_a_results:
        ia = idea_a_results["path_a_xgb_reduced"]
        nf_a = ia.get("n_features","?")
        r(f"  {'Idea A — XGBoost (standard RFE)':<42}  "
          f"{ia['accuracy']:>7.4f}  {ia['f1']:>7.4f}  "
          f"{ia['recall']:>7.4f}  {ia['roc_auc']:>7.4f}  {nf_a:>5}")
        ib_a = idea_a_results.get("path_b_mlp_reduced", {})
        if ib_a:
            r(f"  {'Idea A — FeatureMLP (standard RFE)':<42}  "
              f"{ib_a.get('accuracy',0):>7.4f}  {ib_a.get('f1',0):>7.4f}  "
              f"{ib_a.get('recall',0):>7.4f}  {ib_a.get('roc_auc',0):>7.4f}  "
              f"{ib_a.get('n_features','?'):>5}")

    r(f"  {'Idea B — XGBoost (SHAP-guided RFE)':<42}  "
      f"{step4a_metrics['accuracy']:>7.4f}  {step4a_metrics['f1']:>7.4f}  "
      f"{step4a_metrics['recall']:>7.4f}  {step4a_metrics['roc_auc']:>7.4f}  "
      f"{n_final:>5}  ← vs baseline: {delta(step4a_metrics['accuracy'], BASELINE_EXP11['accuracy'])}")
    r(f"  {'Idea B — FeatureMLP (SHAP-guided RFE)':<42}  "
      f"{step4b_metrics['accuracy']:>7.4f}  {step4b_metrics['f1']:>7.4f}  "
      f"{step4b_metrics['recall']:>7.4f}  {step4b_metrics['roc_auc']:>7.4f}  "
      f"{n_final:>5}  ← vs baseline: {delta(step4b_metrics['accuracy'], BASELINE_EXP11['accuracy'])}")
    r()
    r("GAN ROBUSTNESS")
    r("-" * 50)
    if "status" in gan_results:
        r(f"  {gan_results['status']}")
    else:
        r(f"  Baseline (Exp 8)              : 100.00% evasion")
        r(f"  Idea B XGBoost evasion        : "
          f"{gan_results['ideaB_xgb_evasion_rate']*100:.2f}%  "
          f"(reduced by {gan_results['xgb_evasion_reduction']*100:.2f}%)")
        r(f"  Idea B FeatureMLP evasion     : "
          f"{gan_results['ideaB_mlp_evasion_rate']*100:.2f}%  "
          f"(reduced by {gan_results['mlp_evasion_reduction']*100:.2f}%)")
    r()
    r("CONCLUSION")
    r("-" * 50)
    best_acc  = max(step4a_metrics["accuracy"], step4b_metrics["accuracy"])
    best_name = ("Idea B XGBoost" if step4a_metrics["accuracy"] >=
                 step4b_metrics["accuracy"] else "Idea B FeatureMLP")
    r(f"  Best Idea B model     : {best_name}")
    r(f"  Best Idea B accuracy  : {best_acc:.4f}  "
      f"vs baseline {BASELINE_EXP11['accuracy']:.4f}  "
      f"({delta(best_acc, BASELINE_EXP11['accuracy'])})")
    r(f"  Features used         : {n_final}  vs baseline 67")
    r()
    r("  KEY FINDING: Did SHAP-guided RFE keep more security-meaningful")
    r("  binary features than Idea A's standard gain-score RFE?")
    r("  Compare the selected feature lists between experiments to find out.")
    r("=" * 72)

    report_text = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "final_comparison_report.txt"), "w") as f:
        f.write(report_text)

    log.info(report_text)
    log.info(f"\n  All outputs saved to: {OUT_DIR}/")
    log.info("  Experiment 14 (Idea B) complete.")
    log.info("  Compare final_comparison_report.txt with Experiment 13 to see")
    log.info("  whether SHAP-guided RFE outperforms standard RFE.")


if __name__ == "__main__":
    main()