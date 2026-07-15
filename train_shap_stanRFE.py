"""
experiment_12_idea_a.py
=======================
Experiment 12 — Idea A: SHAP Pre-filter + Standard RFE + Model Comparison

PURPOSE:
    This experiment improves on the Experiment 11 baseline (67-feature FeatureMLP,
    95.60% accuracy) by:

    Step 1 — Train XGBoost on all 67 features
    Step 2 — Compute SHAP values → drop features below importance threshold
    Step 3 — Run standard RFE (using XGBoost gain scores) on remaining features
    Step 4 — Train Path A: XGBoost on reduced features
             Train Path B: FeatureMLP on reduced features
    Step 5 — Compare both paths against the Experiment 11 baseline
    Step 6 — Run GAN attack on both reduced models → measure evasion rate drop

INSTALL REQUIREMENTS (run once before this script):
    pip install xgboost shap scikit-learn

INPUTS:
    phishphresh/multiclass_brand/data/              <- dataset cache
    binary_mahalanobis_ood/models/scaler.pkl        <- baseline scaler
    binary_phishing_adv_gan/logs/adversarial_dataset.csv  <- GAN attack data

OUTPUTS:
    experiment_12_idea_a/
        step1_xgboost_baseline/
            xgboost_baseline_metrics.json   <- XGBoost on all 67 features
        step2_shap/
            shap_values.npy                 <- raw SHAP values
            shap_feature_ranking.csv        <- features ranked by SHAP score
            shap_prefiltered_features.json  <- features kept after threshold
        step3_rfe/
            rfe_feature_ranking.csv         <- RFE elimination order
            rfe_selected_features.json      <- final selected features
        step4_path_a/
            xgboost_reduced_metrics.json    <- XGBoost on reduced features
            xgboost_model.pkl               <- saved XGBoost model
        step4_path_b/
            featuremlp_reduced_metrics.json <- FeatureMLP on reduced features
            featuremlp_model.pth            <- saved FeatureMLP model
        final_comparison_report.txt         <- everything side by side
        final_metrics_summary.json          <- all numbers in one file

HOW TO RUN:
    python3 experiment_12_idea_a.py

BASELINE TO BEAT (from Experiment 11):
    Accuracy : 95.60%
    F1       : 95.04%
    Recall   : 94.22%
    ROC-AUC  : 99.10%
    Features : 67
"""

# ── Standard library ────────────────────────────────────────────────────────
import os, sys, glob, json, logging
from datetime import datetime

# ── Scientific computing ────────────────────────────────────────────────────
import numpy as np
import pandas as pd

# ── Machine learning ────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFECV
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)
import joblib

# ── XGBoost ─────────────────────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: xgboost not installed. Run: pip install xgboost")
    sys.exit(1)

# ── SHAP ────────────────────────────────────────────────────────────────────
try:
    import shap
except ImportError:
    print("ERROR: shap not installed. Run: pip install shap")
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

# ── Paths ───────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "data")
ADV_CSV     = os.path.join(PROJECT_DIR, "binary_phishing_adv_gan",
                           "logs", "adversarial_dataset.csv")
OUT_DIR     = os.path.join(PROJECT_DIR, "experiment_12_idea_a")

# Sub-folders for each step
OUT_STEP1 = os.path.join(OUT_DIR, "step1_xgboost_baseline")
OUT_STEP2 = os.path.join(OUT_DIR, "step2_shap")
OUT_STEP3 = os.path.join(OUT_DIR, "step3_rfe")
OUT_STEP4A = os.path.join(OUT_DIR, "step4_path_a")
OUT_STEP4B = os.path.join(OUT_DIR, "step4_path_b")

for d in [OUT_DIR, OUT_STEP1, OUT_STEP2, OUT_STEP3, OUT_STEP4A, OUT_STEP4B]:
    os.makedirs(d, exist_ok=True)

# ── Reproducibility ─────────────────────────────────────────────────────────
RANDOM_STATE = 42          # same as ALL other experiments — never change this
TEST_SIZE    = 0.20        # same 80/20 split

# ── SHAP pre-filter threshold ────────────────────────────────────────────────
# Features with mean |SHAP| below this are dropped before RFE
# 0.01 means "this feature shifts the prediction by less than 1% on average"
SHAP_THRESHOLD = 0.01

# ── RFE target ───────────────────────────────────────────────────────────────
# RFE will keep between MIN and MAX features, choosing the best via CV
RFE_MIN_FEATURES = 10
RFE_MAX_FEATURES = 35

# ── XGBoost hyperparameters ──────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     300,
    "max_depth":        6,
    "learning_rate":    0.1,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder": False,
    "eval_metric":      "logloss",
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,          # use all CPU cores
}

# ── FeatureMLP hyperparameters ───────────────────────────────────────────────
HIDDEN       = [256, 128, 64]   # same architecture as Experiment 6
DROPOUT      = 0.3
MLP_EPOCHS   = 20
MLP_LR       = 3e-4
BATCH_SIZE   = 512

# ── Baseline numbers from Experiment 11 (for comparison) ────────────────────
BASELINE = {
    "accuracy": 0.9560,
    "f1":       0.9504,
    "recall":   0.9422,
    "roc_auc":  0.9910,
    "n_features": 67
}

# ── Device ───────────────────────────────────────────────────────────────────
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
# MODEL DEFINITION — FeatureMLP (identical to all other experiments)
# ══════════════════════════════════════════════════════════════════════════════
class FeatureMLP(nn.Module):
    """
    Same architecture as Experiment 6/10/11.
    in_dim is variable — will be set to the number of RFE-selected features.
    """
    def __init__(self, in_dim: int, hidden=HIDDEN, dropout=DROPOUT):
        super().__init__()
        layers = []
        prev = in_dim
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
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def compute_metrics(y_true, y_pred, y_prob, label=""):
    """Compute all evaluation metrics and return as dict."""
    acc  = accuracy_score(y_true, y_pred)
    f1   = f1_score(y_true, y_pred, average="binary")
    prec = precision_score(y_true, y_pred, average="binary")
    rec  = recall_score(y_true, y_pred, average="binary")
    auc  = roc_auc_score(y_true, y_prob)
    cm   = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    results = {
        "label":      label,
        "accuracy":   float(acc),
        "f1":         float(f1),
        "precision":  float(prec),
        "recall":     float(rec),
        "roc_auc":    float(auc),
        "TP": int(tp), "TN": int(tn),
        "FP": int(fp), "FN": int(fn),
        "false_positive_rate": float(fp / (fp + tn)),
        "false_negative_rate": float(fn / (fn + tp)),
    }

    log.info(f"  [{label}] Acc={acc:.4f}  F1={f1:.4f}  "
             f"Rec={rec:.4f}  AUC={auc:.4f}")
    return results


def train_featuremlp(X_tr, y_tr, X_te, y_te, n_features, label="FeatureMLP"):
    """Train FeatureMLP and return (model, metrics_dict)."""
    log.info(f"  Training {label} ({n_features} features, {MLP_EPOCHS} epochs)...")

    # Convert to tensors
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
        if epoch % 1 == 0 or epoch == MLP_EPOCHS:
            log.info(f"    Epoch {epoch:02d}/{MLP_EPOCHS}  loss={avg_loss:.4f}")

    # Inference
    model.eval()
    all_preds, all_probs = [], []
    with torch.no_grad():
        for i in range(0, len(X_te_t), BATCH_SIZE):
            xb     = X_te_t[i:i+BATCH_SIZE].to(device)
            logits = model(xb)
            probs  = torch.softmax(logits, dim=1)
            all_preds.extend(logits.argmax(1).cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())

    metrics = compute_metrics(
        y_te, np.array(all_preds), np.array(all_probs), label=label
    )
    return model, metrics


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EXPERIMENT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("=" * 72)
    log.info("  Experiment 13 — Idea A: SHAP Pre-filter + Standard RFE")
    log.info("  Comparing XGBoost vs FeatureMLP on reduced feature set")
    log.info("=" * 72)
    log.info(f"  Device      : {device}")
    log.info(f"  Random seed : {RANDOM_STATE}")
    log.info(f"  Baseline    : Acc={BASELINE['accuracy']:.4f}  "
             f"F1={BASELINE['f1']:.4f}  Features={BASELINE['n_features']}")

    # ══════════════════════════════════════════════════════════════════════════
    # DATA LOADING
    # Same loading logic as every other experiment in the project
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

    log.info(f"  Total : {len(X_all):,}  |  Features : {N_FEAT}")
    log.info(f"  Benign   : {(y_all==0).sum():,}  ({(y_all==0).mean()*100:.1f}%)")
    log.info(f"  Phishing : {(y_all==1).sum():,}  ({(y_all==1).mean()*100:.1f}%)")

    # ── Same exact split as ALL other experiments (random_state=42) ──────────
    idx = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(
        idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_all
    )
    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    log.info(f"  Train : {len(X_tr):,}  |  Test : {len(X_te):,}")

    # ── Scale features ────────────────────────────────────────────────────────
    # We fit a NEW scaler on this experiment's training split
    # (matching the approach used in all training experiments)
    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s   = scaler.transform(X_te).astype(np.float32)
    joblib.dump(scaler, os.path.join(OUT_DIR, "scaler.pkl"))

    # Feature names for readable output
    feature_names = [f"feature_{i:02d}" for i in range(N_FEAT)]

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 1 — Train XGBoost on ALL 67 features
    #
    # WHY: We need a trained model to compute SHAP values from.
    # XGBoost is chosen because it natively supports SHAP and
    # handles the 67 tabular features very well.
    # This also gives us a baseline XGBoost number to compare against.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 1] Training XGBoost on all 67 features (baseline XGB)")
    log.info("=" * 72)
    log.info("  WHY: Need a trained model to compute SHAP values from.")
    log.info("  This also gives us baseline XGBoost accuracy to compare against.")

    xgb_full = XGBClassifier(**XGB_PARAMS)
    xgb_full.fit(
        X_tr_s, y_tr,
        eval_set=[(X_te_s, y_te)],
        verbose=False
    )

    xgb_full_preds = xgb_full.predict(X_te_s)
    xgb_full_probs = xgb_full.predict_proba(X_te_s)[:, 1]
    step1_metrics  = compute_metrics(
        y_te, xgb_full_preds, xgb_full_probs,
        label="XGBoost_67_features"
    )
    step1_metrics["n_features"] = N_FEAT

    with open(os.path.join(OUT_STEP1, "xgboost_baseline_metrics.json"), "w") as f:
        json.dump(step1_metrics, f, indent=2)

    log.info(f"  Step 1 complete. XGBoost on 67 features: "
             f"Acc={step1_metrics['accuracy']:.4f}  F1={step1_metrics['f1']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 2 — Compute SHAP values and pre-filter low-importance features
    #
    # WHY: SHAP (SHapley Additive exPlanations) tells us how much each
    # feature contributed to each individual prediction. A feature with
    # very low mean |SHAP| across all predictions is not helping the model
    # at all — it's noise. We drop these before RFE to save computation time.
    #
    # HOW IT WORKS:
    # For each URL in the background sample, SHAP asks: "if I removed this
    # feature from this prediction, how much would the output change?"
    # It does this for every feature on every URL and averages the absolute
    # change. High average = feature matters a lot. Low average = noise.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 2] Computing SHAP values for all 67 features")
    log.info("=" * 72)
    log.info("  WHY: Identify which features genuinely matter vs noise.")
    log.info("  Features with mean |SHAP| < threshold will be dropped.")
    log.info(f"  SHAP threshold: {SHAP_THRESHOLD}")

    # Use a sample of training data for SHAP — computing on all 676K is slow
    # 5000 samples gives reliable estimates
    sample_size = min(5000, len(X_tr_s))
    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(X_tr_s), size=sample_size, replace=False)
    X_shap_sample = X_tr_s[sample_idx]

    log.info(f"  Computing SHAP on {sample_size:,} training samples...")

    # TreeExplainer is the fastest and most accurate SHAP method for XGBoost
    explainer   = shap.TreeExplainer(xgb_full)
    shap_values = explainer.shap_values(X_shap_sample)

    # shap_values shape: (n_samples, n_features)
    # For binary classification XGBoost returns values for class 1 (phishing)
    if isinstance(shap_values, list):
        # Some versions return [class0_shap, class1_shap]
        shap_vals = shap_values[1]
    else:
        shap_vals = shap_values

    # Mean absolute SHAP value per feature — this is the importance score
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)

    # Save SHAP values
    np.save(os.path.join(OUT_STEP2, "shap_values.npy"), shap_vals)

    # Create ranked feature table
    shap_df = pd.DataFrame({
        "feature_index": range(N_FEAT),
        "feature_name":  feature_names,
        "mean_abs_shap": mean_abs_shap,
        "keep":          mean_abs_shap >= SHAP_THRESHOLD
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    shap_df["rank"] = range(1, len(shap_df) + 1)
    shap_df.to_csv(
        os.path.join(OUT_STEP2, "shap_feature_ranking.csv"), index=False
    )

    # Features that survive the threshold
    kept_features   = shap_df[shap_df["keep"]]["feature_index"].tolist()
    dropped_features = shap_df[~shap_df["keep"]]["feature_index"].tolist()

    shap_filter_result = {
        "threshold":         SHAP_THRESHOLD,
        "original_features": N_FEAT,
        "kept_features":     len(kept_features),
        "dropped_features":  len(dropped_features),
        "kept_indices":      kept_features,
        "dropped_indices":   dropped_features,
        "top_10_by_shap": shap_df.head(10)[
            ["feature_name", "mean_abs_shap"]
        ].to_dict("records")
    }

    with open(os.path.join(OUT_STEP2, "shap_prefiltered_features.json"), "w") as f:
        json.dump(shap_filter_result, f, indent=2)

    log.info(f"  SHAP complete.")
    log.info(f"  Features kept   : {len(kept_features)} / {N_FEAT}")
    log.info(f"  Features dropped: {len(dropped_features)} (below threshold)")
    log.info("  Top 5 features by SHAP importance:")
    for _, row in shap_df.head(5).iterrows():
        log.info(f"    {row['feature_name']:20s}  SHAP={row['mean_abs_shap']:.4f}  "
                 f"{'KEEP' if row['keep'] else 'DROP'}")

    # Apply the SHAP filter — reduce feature matrix to kept features only
    X_tr_shap = X_tr_s[:, kept_features]
    X_te_shap = X_te_s[:, kept_features]
    n_after_shap = len(kept_features)
    log.info(f"  Feature matrix reduced: {N_FEAT} → {n_after_shap}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 3 — Recursive Feature Elimination (Standard RFE with XGBoost)
    #
    # WHY: SHAP pre-filter removed obvious noise. Now RFE does a more careful
    # systematic search for the optimal feature subset. It trains XGBoost,
    # removes the weakest feature (by XGBoost gain score), retrains, and
    # repeats — keeping track of cross-validated accuracy at each step.
    # It finds the exact number of features that maximises accuracy.
    #
    # RFECV = RFE with Cross Validation — it automatically finds the best
    # number of features rather than requiring you to specify it manually.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 3] Recursive Feature Elimination (Standard RFE)")
    log.info("=" * 72)
    log.info("  WHY: Systematically find the optimal subset of features.")
    log.info("  Method: Remove weakest feature (by XGBoost gain) one at a time.")
    log.info("  Cross-validation ensures selected features generalise well.")
    log.info(f"  Starting from {n_after_shap} SHAP-filtered features...")

    # Fresh XGBoost for RFE (faster settings since it runs many times)
    xgb_for_rfe = XGBClassifier(
        n_estimators=100,         # fewer trees for speed during RFE
        max_depth=6,
        learning_rate=0.1,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # RFECV finds the best number of features automatically via cross-validation
    rfe = RFECV(
        estimator=xgb_for_rfe,
        step=1,                          # remove 1 feature at a time
        cv=StratifiedKFold(n_splits=5,   # 5-fold CV — standard for reliability
                           shuffle=True,
                           random_state=RANDOM_STATE),
        scoring="f1",                    # optimise for F1 (better for imbalanced)
        min_features_to_select=RFE_MIN_FEATURES,
        n_jobs=-1,
        verbose=0
    )

    log.info("  Running RFECV (this takes several minutes)...")
    rfe.fit(X_tr_shap, y_tr)

    # Get selected feature indices (relative to SHAP-filtered set)
    rfe_selected_mask    = rfe.support_            # boolean mask
    rfe_selected_local   = np.where(rfe_selected_mask)[0].tolist()

    # Map back to original 67-feature indices
    rfe_selected_original = [kept_features[i] for i in rfe_selected_local]
    n_selected = len(rfe_selected_original)

    # Feature ranking from RFE (1 = selected last / most important)
    rfe_ranking_df = pd.DataFrame({
        "feature_index":    kept_features,
        "feature_name":     [feature_names[i] for i in kept_features],
        "rfe_rank":         rfe.ranking_,      # 1 = kept, >1 = eliminated
        "selected":         rfe_selected_mask,
        "mean_abs_shap":    mean_abs_shap[kept_features]
    }).sort_values("rfe_rank")

    rfe_ranking_df.to_csv(
        os.path.join(OUT_STEP3, "rfe_feature_ranking.csv"), index=False
    )

    rfe_result = {
    "n_features_after_shap": int(n_after_shap),
    "n_features_selected": int(n_selected),
    "optimal_n_features": int(rfe.n_features_),
    "selected_original_indices": [int(idx) for idx in rfe_selected_original],
    "selected_feature_names": [str(feature_names[i]) for i in rfe_selected_original],
    "cv_scores": [float(score) for score in rfe.cv_results_["mean_test_score"]]
    }
    with open(os.path.join(OUT_STEP3, "rfe_selected_features.json"), "w") as f:
        json.dump(rfe_result, f, indent=2)

    log.info(f"  RFE complete.")
    log.info(f"  Features after RFE: {n_selected} (from {n_after_shap})")
    log.info(f"  Feature reduction:  {N_FEAT} → {n_after_shap} → {n_selected}")
    log.info("  Selected features:")
    for idx in rfe_selected_original:
        shap_score = mean_abs_shap[idx]
        log.info(f"    {feature_names[idx]:20s}  SHAP={shap_score:.4f}")

    # Apply RFE selection — final reduced feature matrices
    X_tr_reduced = X_tr_s[:, rfe_selected_original]
    X_te_reduced = X_te_s[:, rfe_selected_original]

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4A — Path A: Train XGBoost on the reduced feature set
    #
    # WHY: This is the main hypothesis of Idea A — does XGBoost with fewer,
    # better features outperform the original 67-feature FeatureMLP?
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info(f"[STEP 4A] Path A: XGBoost on {n_selected} reduced features")
    log.info("=" * 72)

    xgb_reduced = XGBClassifier(**XGB_PARAMS)
    xgb_reduced.fit(
        X_tr_reduced, y_tr,
        eval_set=[(X_te_reduced, y_te)],
        verbose=False
    )

    xgb_red_preds = xgb_reduced.predict(X_te_reduced)
    xgb_red_probs = xgb_reduced.predict_proba(X_te_reduced)[:, 1]
    step4a_metrics = compute_metrics(
        y_te, xgb_red_preds, xgb_red_probs,
        label=f"XGBoost_{n_selected}_features"
    )
    step4a_metrics["n_features"] = n_selected
    step4a_metrics["cr"] = classification_report(
        y_te, xgb_red_preds, target_names=["benign", "phishing"]
    )

    joblib.dump(xgb_reduced, os.path.join(OUT_STEP4A, "xgboost_model.pkl"))
    with open(os.path.join(OUT_STEP4A, "xgboost_reduced_metrics.json"), "w") as f:
        json.dump(step4a_metrics, f, indent=2)

    log.info(f"  Path A complete. XGBoost on {n_selected} features: "
             f"Acc={step4a_metrics['accuracy']:.4f}  F1={step4a_metrics['f1']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 4B — Path B: Train FeatureMLP on the reduced feature set
    #
    # WHY: This tells us whether feature reduction ALONE (regardless of model)
    # helps. If FeatureMLP on 20-30 features beats FeatureMLP on 67 features,
    # the improvement is from better features, not a better model.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info(f"[STEP 4B] Path B: FeatureMLP on {n_selected} reduced features")
    log.info("=" * 72)

    mlp_model, step4b_metrics = train_featuremlp(
        X_tr_reduced, y_tr,
        X_te_reduced, y_te,
        n_features=n_selected,
        label=f"FeatureMLP_{n_selected}_features"
    )
    step4b_metrics["n_features"] = n_selected
    step4b_metrics["cr"] = classification_report(
        y_te,
        [int(p) for p in mlp_model(
            torch.tensor(X_te_reduced, dtype=torch.float32).to(device)
        ).argmax(1).cpu().numpy()],
        target_names=["benign", "phishing"]
    )

    torch.save(mlp_model.state_dict(), os.path.join(OUT_STEP4B, "featuremlp_model.pth"))
    with open(os.path.join(OUT_STEP4B, "featuremlp_reduced_metrics.json"), "w") as f:
        json.dump(step4b_metrics, f, indent=2)

    log.info(f"  Path B complete. FeatureMLP on {n_selected} features: "
             f"Acc={step4b_metrics['accuracy']:.4f}  F1={step4b_metrics['f1']:.4f}")

    # ══════════════════════════════════════════════════════════════════════════
    # STEP 5 — GAN Robustness Test
    #
    # WHY: Accuracy alone doesn't tell the whole story for this project.
    # The MAIN vulnerability in the original project is that a GAN can fool
    # the FeatureMLP with 100% evasion. Does our reduced model resist this?
    #
    # We load the adversarial_dataset.csv from Experiment 8 (GAN attack)
    # and test both our new models against it. Lower evasion rate = better.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STEP 5] GAN Robustness Test")
    log.info("=" * 72)

    gan_results = {}

    if not os.path.exists(ADV_CSV):
        log.warning(f"  GAN adversarial dataset not found: {ADV_CSV}")
        log.warning("  Run train_binary_gan_adv.py (Experiment 8) first.")
        log.warning("  Skipping GAN robustness test.")
        gan_results["status"] = "skipped — adversarial_dataset.csv not found"
    else:
        log.info(f"  Loading GAN adversarial dataset: {ADV_CSV}")
        adv_df = pd.read_csv(ADV_CSV)

        # Get feature columns (everything except label columns)
        feat_cols = [c for c in adv_df.columns
                     if c not in ("label", "original_label", "url")]
        X_adv = adv_df[feat_cols].values.astype(np.float32)
        y_adv = np.ones(len(X_adv), dtype=np.int64)  # all are phishing

        log.info(f"  GAN samples: {len(X_adv):,}")

        # Scale adversarial samples using our scaler
        X_adv_s = scaler.transform(X_adv).astype(np.float32)

        # Select only the RFE-selected features from the adversarial samples
        # (the GAN generated all 67 features — we only use the ones we selected)
        if X_adv_s.shape[1] >= max(rfe_selected_original) + 1:
            X_adv_reduced = X_adv_s[:, rfe_selected_original]

            # Test XGBoost reduced
            adv_preds_xgb = xgb_reduced.predict(X_adv_reduced)
            xgb_evasion   = float((adv_preds_xgb == 0).mean())  # predicted benign

            # Test FeatureMLP reduced
            mlp_model.eval()
            with torch.no_grad():
                xb_adv   = torch.tensor(X_adv_reduced, dtype=torch.float32).to(device)
                adv_logits = mlp_model(xb_adv)
                adv_preds_mlp = adv_logits.argmax(1).cpu().numpy()
            mlp_evasion = float((adv_preds_mlp == 0).mean())

            gan_results = {
                "n_adversarial_samples": len(X_adv),
                "baseline_evasion_rate": 1.00,    # original 100% from Exp 8
                "xgb_reduced_evasion_rate":  xgb_evasion,
                "mlp_reduced_evasion_rate":  mlp_evasion,
                "xgb_evasion_reduction": float(1.00 - xgb_evasion),
                "mlp_evasion_reduction": float(1.00 - mlp_evasion),
            }

            log.info(f"  Baseline evasion rate   : 100.00% (original Exp 8)")
            log.info(f"  XGBoost reduced evasion : {xgb_evasion*100:.2f}%")
            log.info(f"  FeatureMLP reduced evasion: {mlp_evasion*100:.2f}%")
        else:
            log.warning("  Feature count mismatch — GAN data has fewer features")
            gan_results["status"] = "skipped — feature count mismatch"

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL — Save comparison report
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[FINAL] Saving comparison report")
    log.info("=" * 72)

    # Summary JSON
    summary = {
        "experiment":       13,
        "idea":             "A",
        "description":      "SHAP pre-filter + Standard RFE + XGBoost vs FeatureMLP",
        "timestamp":        datetime.now().isoformat(),
        "feature_reduction": {
            "original":       N_FEAT,
            "after_shap":     n_after_shap,
            "after_rfe":      n_selected,
            "selected_names": [feature_names[i] for i in rfe_selected_original]
        },
        "baseline_exp11": BASELINE,
        "step1_xgb_67_features": {
            "accuracy": step1_metrics["accuracy"],
            "f1":       step1_metrics["f1"],
            "recall":   step1_metrics["recall"],
            "roc_auc":  step1_metrics["roc_auc"],
        },
        "path_a_xgb_reduced": {
            "accuracy": step4a_metrics["accuracy"],
            "f1":       step4a_metrics["f1"],
            "recall":   step4a_metrics["recall"],
            "roc_auc":  step4a_metrics["roc_auc"],
            "n_features": n_selected,
        },
        "path_b_mlp_reduced": {
            "accuracy": step4b_metrics["accuracy"],
            "f1":       step4b_metrics["f1"],
            "recall":   step4b_metrics["recall"],
            "roc_auc":  step4b_metrics["roc_auc"],
            "n_features": n_selected,
        },
        "gan_robustness": gan_results
    }

    with open(os.path.join(OUT_DIR, "final_metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Human-readable report
    def delta(new, old):
        d = (new - old) * 100
        sign = "+" if d >= 0 else ""
        return f"{sign}{d:.2f}%"

    report_lines = []
    def r(line=""): report_lines.append(line)

    r("=" * 72)
    r("  EXPERIMENT 13 — IDEA A FINAL REPORT")
    r("  SHAP Pre-filter + Standard RFE + XGBoost vs FeatureMLP")
    r("=" * 72)
    r()
    r("FEATURE REDUCTION PIPELINE")
    r("-" * 40)
    r(f"  Original features       : {N_FEAT}")
    r(f"  After SHAP pre-filter   : {n_after_shap}  "
      f"(dropped {N_FEAT - n_after_shap} noise features)")
    r(f"  After RFE               : {n_selected}  "
      f"(dropped {n_after_shap - n_selected} more)")
    r(f"  Total reduction         : {N_FEAT} → {n_selected}  "
      f"({(1 - n_selected/N_FEAT)*100:.1f}% fewer features)")
    r()
    r("SELECTED FEATURES")
    r("-" * 40)
    for i, idx in enumerate(rfe_selected_original, 1):
        r(f"  {i:2d}. {feature_names[idx]:25s}  SHAP={mean_abs_shap[idx]:.4f}")
    r()
    r("PERFORMANCE COMPARISON")
    r("-" * 72)
    r(f"  {'Model':<35}  {'Acc':>7}  {'F1':>7}  "
      f"{'Recall':>7}  {'AUC':>7}  {'Features':>8}")
    r("-" * 72)
    r(f"  {'Baseline (Exp11 FeatureMLP 67f)':<35}  "
      f"{BASELINE['accuracy']:>7.4f}  {BASELINE['f1']:>7.4f}  "
      f"{BASELINE['recall']:>7.4f}  {BASELINE['roc_auc']:>7.4f}  {67:>8}")
    r(f"  {'XGBoost (67 features, Step 1)':<35}  "
      f"{step1_metrics['accuracy']:>7.4f}  {step1_metrics['f1']:>7.4f}  "
      f"{step1_metrics['recall']:>7.4f}  {step1_metrics['roc_auc']:>7.4f}  {67:>8}")
    r(f"  {'Path A: XGBoost (reduced)':<35}  "
      f"{step4a_metrics['accuracy']:>7.4f}  {step4a_metrics['f1']:>7.4f}  "
      f"{step4a_metrics['recall']:>7.4f}  {step4a_metrics['roc_auc']:>7.4f}  "
      f"{n_selected:>8}  ← vs baseline: {delta(step4a_metrics['accuracy'], BASELINE['accuracy'])}")
    r(f"  {'Path B: FeatureMLP (reduced)':<35}  "
      f"{step4b_metrics['accuracy']:>7.4f}  {step4b_metrics['f1']:>7.4f}  "
      f"{step4b_metrics['recall']:>7.4f}  {step4b_metrics['roc_auc']:>7.4f}  "
      f"{n_selected:>8}  ← vs baseline: {delta(step4b_metrics['accuracy'], BASELINE['accuracy'])}")
    r()
    r("GAN ROBUSTNESS")
    r("-" * 40)
    if "status" in gan_results:
        r(f"  {gan_results['status']}")
    else:
        r(f"  Baseline evasion rate (Exp 8)  : 100.00%")
        r(f"  Path A XGBoost evasion rate    : "
          f"{gan_results['xgb_reduced_evasion_rate']*100:.2f}%  "
          f"(reduction: {gan_results['xgb_evasion_reduction']*100:.2f}%)")
        r(f"  Path B FeatureMLP evasion rate : "
          f"{gan_results['mlp_reduced_evasion_rate']*100:.2f}%  "
          f"(reduction: {gan_results['mlp_evasion_reduction']*100:.2f}%)")
    r()
    r("CONCLUSION")
    r("-" * 40)
    best_acc  = max(step4a_metrics["accuracy"], step4b_metrics["accuracy"])
    best_name = "Path A (XGBoost)" if (
        step4a_metrics["accuracy"] >= step4b_metrics["accuracy"]
    ) else "Path B (FeatureMLP)"
    r(f"  Best performing model: {best_name}")
    r(f"  Best accuracy        : {best_acc:.4f} vs baseline {BASELINE['accuracy']:.4f}")
    r(f"  Feature count        : {n_selected} vs baseline {N_FEAT}")
    r(f"  Accuracy per feature : {best_acc/n_selected:.4f} vs baseline "
      f"{BASELINE['accuracy']/N_FEAT:.4f}")
    r()
    r("  This result feeds directly into Experiment 14 (Idea B)")
    r("  where SHAP-guided RFE will be compared against this standard RFE result.")
    r("=" * 72)

    report_text = "\n".join(report_lines)
    report_path = os.path.join(OUT_DIR, "final_comparison_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    log.info(report_text)
    log.info(f"\n  All outputs saved to: {OUT_DIR}/")
    log.info("  experiment_13_idea_a/ is complete.")
    log.info("  Next: Run experiment_14_idea_b.py (SHAP-guided RFE)")


if __name__ == "__main__":
    main()