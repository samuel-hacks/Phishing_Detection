"""
experiment_14_final.py
======================
Experiment 14 — Final Experiment: SHAP + RFE Feature Selection
XGBoost-only comparison across three setups + GAN evasion test

WHAT THIS EXPERIMENT DOES:
    Runs three XGBoost models back to back and compares them:

    MODEL 1 — Baseline
        XGBoost trained on all 67 features
        (reproduces Experiment 11 but with XGBoost instead of FeatureMLP)

    MODEL 2 — Idea A: SHAP pre-filter + Standard RFE
        SHAP values computed once on baseline model
        Features below threshold dropped
        Standard RFE (XGBoost gain score) eliminates remaining weak features
        XGBoost retrained on reduced feature set

    MODEL 3 — Idea B: SHAP pre-filter + SHAP-Guided RFE
        Same SHAP pre-filter as Idea A
        But RFE loop RECOMPUTES SHAP at every elimination step
        This is unbiased — does not undervalue binary security features
        XGBoost retrained on final selected features

    THEN: GAN Evasion Test on all three models
        Loads adversarial_dataset.csv from Experiment 8
        Tests what % of GAN adversarial vectors fool each model
        Shows whether feature reduction improves robustness

INSTALL:
    pip install xgboost shap

HOW TO RUN:
    python3 experiment_14_final.py

OUTPUTS:
    experiment_14_final/
        metrics_baseline.json
        metrics_idea_a.json
        metrics_idea_b.json
        shap_feature_ranking.csv
        idea_a_rfe_log.csv
        idea_b_shap_rfe_log.csv
        idea_a_selected_features.json
        idea_b_selected_features.json
        models/
            xgb_baseline.pkl
            xgb_idea_a.pkl
            xgb_idea_b.pkl
            scaler.pkl
        EXPERIMENT_14_FINAL_REPORT.txt   <- the main output to read
"""

import os, sys, glob, json, logging
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix, classification_report
)

try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: xgboost not installed. Run: pip install xgboost")
    sys.exit(1)

try:
    import shap
except ImportError:
    print("ERROR: shap not installed. Run: pip install shap")
    sys.exit(1)

from tqdm import tqdm

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "data")
ADV_CSV     = os.path.join(PROJECT_DIR, "binary_phishing_adv_gan",
                           "logs", "adversarial_dataset.csv")
OUT_DIR     = os.path.join(PROJECT_DIR, "experiment_14_final")
OUT_MODELS  = os.path.join(OUT_DIR, "models")

for d in [OUT_DIR, OUT_MODELS]:
    os.makedirs(d, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS — do not change these, must match all other experiments
# ══════════════════════════════════════════════════════════════════════════════
RANDOM_STATE     = 42
TEST_SIZE        = 0.20

# SHAP settings
SHAP_THRESHOLD   = 0.01     # features with mean |SHAP| below this are noise
SHAP_SAMPLE_SIZE = 5000     # number of training samples used for SHAP

# RFE settings
TARGET_FEATURES  = 15       # Idea B stops when this many features remain
CV_FOLDS         = 3        # cross-validation folds inside RFE

# XGBoost — full model (baseline and final Idea A / Idea B models)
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

# XGBoost — fast version used INSIDE the RFE loop (trains many times)
XGB_RFE = {
    "n_estimators":      100,
    "max_depth":         6,
    "learning_rate":     0.1,
    "eval_metric":       "logloss",
    "random_state":      RANDOM_STATE,
    "n_jobs":            -1,
}

# Baseline from Experiment 11 (FeatureMLP 67 features)
EXP11_BASELINE = {
    "accuracy": 0.9560,
    "f1":       0.9504,
    "recall":   0.9422,
    "roc_auc":  0.9910,
    "n_features": 67
}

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
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def eval_xgb(model, X_te, y_te, label, n_features):
    """Run XGBoost inference and compute all metrics. Return dict."""
    preds = model.predict(X_te)
    probs = model.predict_proba(X_te)[:, 1]
    acc   = accuracy_score(y_te, preds)
    f1    = f1_score(y_te, preds, average="binary")
    prec  = precision_score(y_te, preds, average="binary")
    rec   = recall_score(y_te, preds, average="binary")
    auc   = roc_auc_score(y_te, probs)
    cm    = confusion_matrix(y_te, preds)
    tn, fp, fn, tp = cm.ravel()
    cr    = classification_report(y_te, preds, target_names=["benign", "phishing"])
    log.info(f"  [{label}]  Acc={acc:.4f}  F1={f1:.4f}  "
             f"Rec={rec:.4f}  AUC={auc:.4f}  Features={n_features}")
    return {
        "label":                label,
        "n_features":           n_features,
        "accuracy":             float(acc),
        "f1":                   float(f1),
        "precision":            float(prec),
        "recall":               float(rec),
        "roc_auc":              float(auc),
        "TP":                   int(tp),
        "TN":                   int(tn),
        "FP":                   int(fp),
        "FN":                   int(fn),
        "false_positive_rate":  float(fp / (fp + tn)),
        "false_negative_rate":  float(fn / (fn + tp)),
        "classification_report": cr,
    }


def get_shap_scores(model, X_sample):
    """
    Compute mean absolute SHAP value per feature for an XGBoost model.
    Returns numpy array of shape (n_features,).
    Called once at start (pre-filter) and at every step of Idea B loop.
    """
    explainer   = shap.TreeExplainer(model)
    shap_vals   = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]      # class 1 = phishing
    return np.abs(shap_vals).mean(axis=0)


def gan_evasion(model, X_adv_selected, label):
    """
    Test how many GAN adversarial vectors fool this model.
    Evasion = model predicts benign (0) on a phishing adversarial vector.
    Returns evasion rate as float 0.0-1.0.
    """
    preds     = model.predict(X_adv_selected)
    n_evaded  = int((preds == 0).sum())
    rate      = n_evaded / len(preds)
    log.info(f"  GAN [{label}]: {n_evaded:,}/{len(preds):,} evaded "
             f"({rate*100:.2f}%)")
    return rate, n_evaded


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("=" * 72)
    log.info("  EXPERIMENT 14 — Final: SHAP + RFE Feature Selection")
    log.info("  XGBoost Baseline vs Idea A vs Idea B + GAN Evasion Test")
    log.info("=" * 72)

    # ══════════════════════════════════════════════════════════════════════════
    # DATA LOADING
    # Exact same logic as every other experiment in the project.
    # Keys: d["features"] for feature matrix, d["targets"] for brand labels.
    # Empty target string = benign (0), any brand name = phishing (1).
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n[DATA] Loading dataset chunks from cache...")

    train_chunks = sorted(glob.glob(os.path.join(DATA_DIR, "train", "chunk_*.npz")))
    test_chunks  = sorted(glob.glob(os.path.join(DATA_DIR, "test",  "chunk_*.npz")))

    if not train_chunks and not test_chunks:
        log.error(f"No .npz chunks found in {DATA_DIR}")
        log.error("Run train_multiclass_brand.py (Experiment 1) first.")
        sys.exit(1)

    feat_parts, tgt_parts = [], []
    for chunk in tqdm(train_chunks + test_chunks, desc="  Loading chunks"):
        d = np.load(chunk, allow_pickle=True)
        feat_parts.append(d["features"])
        tgt_parts.extend(d["targets"].tolist())

    X_all  = np.vstack(feat_parts).astype(np.float32)
    y_all  = np.array(
        [0 if str(t or "").strip() == "" else 1 for t in tgt_parts],
        dtype=np.int64
    )
    N_FEAT = X_all.shape[1]
    FNAMES = [f"feature_{i:02d}" for i in range(N_FEAT)]

    log.info(f"  Loaded   : {len(X_all):,} URLs  |  {N_FEAT} features")
    log.info(f"  Benign   : {(y_all==0).sum():,}  ({(y_all==0).mean()*100:.1f}%)")
    log.info(f"  Phishing : {(y_all==1).sum():,}  ({(y_all==1).mean()*100:.1f}%)")

    # Same exact 80/20 split as ALL experiments — random_state=42, stratified
    idx = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(
        idx, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y_all
    )
    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    # Fit scaler on training data only, transform both
    scaler  = StandardScaler()
    X_tr_s  = scaler.fit_transform(X_tr).astype(np.float32)
    X_te_s  = scaler.transform(X_te).astype(np.float32)
    joblib.dump(scaler, os.path.join(OUT_MODELS, "scaler.pkl"))

    log.info(f"  Train : {len(X_tr):,}  |  Test : {len(X_te):,}")

    # Fixed SHAP sample — same 5000 rows used at every SHAP computation step
    rng         = np.random.RandomState(RANDOM_STATE)
    shap_idx    = rng.choice(len(X_tr_s), size=SHAP_SAMPLE_SIZE, replace=False)

    # ══════════════════════════════════════════════════════════════════════════
    # MODEL 1 — BASELINE
    # XGBoost on all 67 features.
    # This is the reference point. Everything else is compared against this.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[MODEL 1] BASELINE — XGBoost on all 67 features")
    log.info("=" * 72)

    xgb_base = XGBClassifier(**XGB_PARAMS)
    xgb_base.fit(
        X_tr_s, y_tr,
        eval_set=[(X_te_s, y_te)],
        verbose=False
    )
    joblib.dump(xgb_base, os.path.join(OUT_MODELS, "xgb_baseline.pkl"))
    m_base = eval_xgb(xgb_base, X_te_s, y_te, "Baseline_XGB_67f", N_FEAT)
    with open(os.path.join(OUT_DIR, "metrics_baseline.json"), "w") as f:
        json.dump(m_base, f, indent=2)

    # ══════════════════════════════════════════════════════════════════════════
    # SHARED STEP — SHAP PRE-FILTER
    # Both Idea A and Idea B use the same pre-filter.
    # Compute SHAP on the baseline model → drop features below threshold.
    # This removes confirmed noise features before the RFE loops run.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[SHAP PRE-FILTER] Computing SHAP on baseline model")
    log.info(f"  Sample size : {SHAP_SAMPLE_SIZE:,} training URLs")
    log.info(f"  Threshold   : {SHAP_THRESHOLD}  (features below this = noise)")
    log.info("=" * 72)

    X_shap_full      = X_tr_s[shap_idx]              # shape: (5000, 67)
    initial_shap_scores = get_shap_scores(xgb_base, X_shap_full)

    # Build ranked feature table
    shap_df = pd.DataFrame({
        "feature_index":  range(N_FEAT),
        "feature_name":   FNAMES,
        "mean_abs_shap":  initial_shap_scores,
        "keep":           initial_shap_scores >= SHAP_THRESHOLD
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    shap_df.to_csv(os.path.join(OUT_DIR, "shap_feature_ranking.csv"), index=False)

    prefilter_indices  = shap_df[shap_df["keep"]]["feature_index"].tolist()
    n_after_prefilter  = len(prefilter_indices)
    n_dropped_prefilter = N_FEAT - n_after_prefilter

    log.info(f"  Pre-filter result: {N_FEAT} → {n_after_prefilter} features  "
             f"(dropped {n_dropped_prefilter} noise features)")
    log.info("  Top 8 features by SHAP importance:")
    for _, row in shap_df.head(8).iterrows():
        log.info(f"    {row['feature_name']:20s}  SHAP={row['mean_abs_shap']:.4f}  "
                 f"{'KEEP' if row['keep'] else 'DROP'}")

    # ══════════════════════════════════════════════════════════════════════════
    # MODEL 2 — IDEA A: STANDARD RFE
    # Uses XGBoost gain score to decide which feature to drop at each step.
    # Faster than Idea B because SHAP is not recomputed inside the loop.
    # Weakness: gain score is biased against binary features.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[MODEL 2] IDEA A — Standard RFE with XGBoost gain scores")
    log.info(f"  Starting from {n_after_prefilter} SHAP-filtered features")
    log.info("  Dropping feature with lowest XGBoost gain score each step")
    log.info("=" * 72)

    # We use sklearn's RFECV which automatically finds the optimal feature count
    from sklearn.feature_selection import RFECV

    xgb_for_rfe_a = XGBClassifier(**XGB_RFE)

    rfe_a = RFECV(
        estimator=xgb_for_rfe_a,
        step=1,
        cv=StratifiedKFold(
            n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
        ),
        scoring="f1",
        min_features_to_select=TARGET_FEATURES,
        n_jobs=-1,
        verbose=0
    )

    X_tr_prefiltered = X_tr_s[:, prefilter_indices]
    X_te_prefiltered = X_te_s[:, prefilter_indices]

    log.info(f"  Running RFECV on {n_after_prefilter} features "
             f"(this takes ~10-20 minutes)...")
    rfe_a.fit(X_tr_prefiltered, y_tr)

    # Map selected features back to original 67-feature indices
    rfe_a_local    = np.where(rfe_a.support_)[0].tolist()
    rfe_a_original = [prefilter_indices[i] for i in rfe_a_local]
    n_idea_a       = len(rfe_a_original)

    # Save RFE ranking
    rfe_a_df = pd.DataFrame({
        "feature_index":  prefilter_indices,
        "feature_name":   [FNAMES[i] for i in prefilter_indices],
        "rfe_rank":       rfe_a.ranking_,
        "selected":       rfe_a.support_,
        "mean_abs_shap":  initial_shap_scores[prefilter_indices]
    }).sort_values("rfe_rank")
    rfe_a_df.to_csv(os.path.join(OUT_DIR, "idea_a_rfe_log.csv"), index=False)

    with open(os.path.join(OUT_DIR, "idea_a_selected_features.json"), "w") as f:
        json.dump({
            "n_original":    N_FEAT,
            "n_prefiltered": n_after_prefilter,
            "n_selected":    n_idea_a,
            "selected_original_indices": rfe_a_original,
            "selected_names": [FNAMES[i] for i in rfe_a_original]
        }, f, indent=2)

    log.info(f"  Idea A RFE: {n_after_prefilter} → {n_idea_a} features selected")
    log.info(f"  Total reduction: {N_FEAT} → {n_idea_a}")
    log.info("  Idea A selected features:")
    for idx in rfe_a_original:
        log.info(f"    {FNAMES[idx]:25s}  SHAP={initial_shap_scores[idx]:.4f}")

    # Train final XGBoost on Idea A features
    X_tr_a = X_tr_s[:, rfe_a_original]
    X_te_a = X_te_s[:, rfe_a_original]

    xgb_a = XGBClassifier(**XGB_PARAMS)
    xgb_a.fit(X_tr_a, y_tr, eval_set=[(X_te_a, y_te)], verbose=False)
    joblib.dump(xgb_a, os.path.join(OUT_MODELS, "xgb_idea_a.pkl"))
    m_a = eval_xgb(xgb_a, X_te_a, y_te, f"IdeaA_XGB_{n_idea_a}f", n_idea_a)
    with open(os.path.join(OUT_DIR, "metrics_idea_a.json"), "w") as f:
        json.dump(m_a, f, indent=2)

    # ══════════════════════════════════════════════════════════════════════════
    # MODEL 3 — IDEA B: SHAP-GUIDED RFE
    # Recomputes SHAP at every elimination step.
    # Unbiased — binary security features get a fair chance to survive.
    # More expensive but more principled.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[MODEL 3] IDEA B — SHAP-Guided RFE")
    log.info(f"  Starting from {n_after_prefilter} SHAP-filtered features")
    log.info("  SHAP recomputed at EVERY elimination step — no gain-score bias")
    log.info(f"  Target: {TARGET_FEATURES} features")
    log.info("=" * 72)

    active   = prefilter_indices.copy()   # tracks current active feature indices
    elim_log = []                          # records every elimination step
    cv_log   = []
    cv_split = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    step = 0

    while len(active) > TARGET_FEATURES:
        step += 1
        n_now = len(active)

        # Current feature matrices
        X_tr_now   = X_tr_s[:, active]
        X_shap_now = X_shap_full[:, active]

        # Retrain XGBoost on current features
        xgb_step = XGBClassifier(**XGB_RFE)
        xgb_step.fit(X_tr_now, y_tr, verbose=False)

        # Cross-validated F1 — tracks whether we're still above baseline
        cv_f1 = float(cross_val_score(
            XGBClassifier(**XGB_RFE), X_tr_now, y_tr,
            cv=cv_split, scoring="f1", n_jobs=-1
        ).mean())
        cv_log.append({"step": step, "n_features": n_now, "cv_f1": cv_f1})

        # Recompute SHAP on current model — THIS is the key step
        shap_now = get_shap_scores(xgb_step, X_shap_now)

        # Drop feature with lowest mean |SHAP|
        local_drop    = int(np.argmin(shap_now))
        original_drop = active[local_drop]
        drop_score    = float(shap_now[local_drop])

        elim_log.append({
            "step":             step,
            "n_before":         n_now,
            "dropped_index":    original_drop,
            "dropped_name":     FNAMES[original_drop],
            "dropped_shap":     drop_score,
            "cv_f1":            cv_f1,
            "n_after":          n_now - 1,
        })

        active.pop(local_drop)

        # Print progress every 5 steps
        if step % 5 == 0 or len(active) == TARGET_FEATURES:
            log.info(f"  Step {step:3d} | {n_now}→{n_now-1} features | "
                     f"Dropped: {FNAMES[original_drop]:22s} "
                     f"SHAP={drop_score:.4f} | CV-F1={cv_f1:.4f}")

    # Save logs
    pd.DataFrame(elim_log).to_csv(
        os.path.join(OUT_DIR, "idea_b_shap_rfe_log.csv"), index=False
    )
    pd.DataFrame(cv_log).to_csv(
        os.path.join(OUT_DIR, "idea_b_cv_scores.csv"), index=False
    )

    rfe_b_original = active
    n_idea_b       = len(rfe_b_original)

    with open(os.path.join(OUT_DIR, "idea_b_selected_features.json"), "w") as f:
        json.dump({
            "n_original":    N_FEAT,
            "n_prefiltered": n_after_prefilter,
            "n_selected":    n_idea_b,
            "selected_original_indices": rfe_b_original,
            "selected_names": [FNAMES[i] for i in rfe_b_original]
        }, f, indent=2)

    log.info(f"\n  Idea B SHAP-RFE complete.")
    log.info(f"  Reduction: {N_FEAT} → {n_after_prefilter} → {n_idea_b}")
    log.info("  Idea B selected features:")
    for idx in sorted(rfe_b_original, key=lambda i: initial_shap_scores[i], reverse=True):
        log.info(f"    {FNAMES[idx]:25s}  SHAP={initial_shap_scores[idx]:.4f}")

    # Train final XGBoost on Idea B features
    X_tr_b = X_tr_s[:, rfe_b_original]
    X_te_b = X_te_s[:, rfe_b_original]

    xgb_b = XGBClassifier(**XGB_PARAMS)
    xgb_b.fit(X_tr_b, y_tr, eval_set=[(X_te_b, y_te)], verbose=False)
    joblib.dump(xgb_b, os.path.join(OUT_MODELS, "xgb_idea_b.pkl"))
    m_b = eval_xgb(xgb_b, X_te_b, y_te, f"IdeaB_XGB_{n_idea_b}f", n_idea_b)
    with open(os.path.join(OUT_DIR, "metrics_idea_b.json"), "w") as f:
        json.dump(m_b, f, indent=2)

    # ══════════════════════════════════════════════════════════════════════════
    # GAN EVASION TEST — all three models
    # Load adversarial_dataset.csv from Experiment 8.
    # For each model: select only the features it uses, run inference,
    # count how many adversarial vectors it predicts as benign (evasion).
    # Lower evasion rate = better defense.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[GAN EVASION TEST] Testing all three models")
    log.info("=" * 72)

    gan = {"status": "skipped"}

    if not os.path.exists(ADV_CSV):
        log.warning(f"  adversarial_dataset.csv not found at: {ADV_CSV}")
        log.warning("  Run train_binary_gan_adv.py (Experiment 8) first.")
        log.warning("  GAN evasion test skipped.")
    else:
        adv_df    = pd.read_csv(ADV_CSV)
        feat_cols = [c for c in adv_df.columns
                     if c not in ("label", "original_label", "url")]
        X_adv     = adv_df[feat_cols].values.astype(np.float32)
        n_adv     = len(X_adv)

        log.info(f"  Loaded {n_adv:,} adversarial samples  "
                 f"(all are phishing disguised as benign)")
        log.info(f"  Evasion = model predicts benign on a phishing adversarial vector")

        # Scale adversarial samples using the same scaler fit on training data
        X_adv_s = scaler.transform(X_adv).astype(np.float32)

        max_idx = max(
            max(rfe_a_original, default=0),
            max(rfe_b_original, default=0),
            N_FEAT - 1
        )
        if X_adv_s.shape[1] < max_idx + 1:
            log.warning("  Adversarial data has fewer features than expected.")
            log.warning("  GAN test skipped.")
        else:
            # Baseline — all 67 features
            rate_base, n_base = gan_evasion(
                xgb_base, X_adv_s, "Baseline_XGB_67f"
            )
            # Idea A — reduced features
            rate_a, n_a = gan_evasion(
                xgb_a, X_adv_s[:, rfe_a_original], f"IdeaA_XGB_{n_idea_a}f"
            )
            # Idea B — reduced features
            rate_b, n_b = gan_evasion(
                xgb_b, X_adv_s[:, rfe_b_original], f"IdeaB_XGB_{n_idea_b}f"
            )

            gan = {
                "n_adversarial_samples":     n_adv,
                "original_exp8_evasion":     1.00,
                "baseline_xgb_evasion":      float(rate_base),
                "idea_a_xgb_evasion":        float(rate_a),
                "idea_b_xgb_evasion":        float(rate_b),
                "baseline_evaded":           int(n_base),
                "idea_a_evaded":             int(n_a),
                "idea_b_evaded":             int(n_b),
            }

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL REPORT
    # Everything in one clean readable file.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[REPORT] Writing final report...")
    log.info("=" * 72)

    def d(new, old):
        diff = (new - old) * 100
        sign = "+" if diff >= 0 else ""
        return f"{sign}{diff:.2f}%"

    lines = []
    def w(t=""): lines.append(t)

    w("=" * 72)
    w("  EXPERIMENT 14 — FINAL REPORT")
    w("  SHAP + RFE Feature Selection for Phishing Detection")
    w(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 72)

    w()
    w("RESEARCH QUESTION")
    w("-" * 50)
    w("  Can we reduce the 67 URL features to a smaller, better set")
    w("  that achieves equal or higher accuracy AND is more resistant")
    w("  to GAN-based adversarial attacks?")

    w()
    w("THREE MODELS COMPARED")
    w("-" * 50)
    w("  Baseline : XGBoost on all 67 features")
    w("  Idea A   : XGBoost on features selected by SHAP pre-filter")
    w("             + standard RFE (uses XGBoost gain score to eliminate)")
    w("  Idea B   : XGBoost on features selected by SHAP pre-filter")
    w("             + SHAP-guided RFE (recomputes SHAP at every step)")
    w("             Key advantage: unbiased — does not undervalue binary")
    w("             security features like has_ip_address, is_suspicious_tld")

    w()
    w("FEATURE REDUCTION SUMMARY")
    w("-" * 50)
    w(f"  Original features             : {N_FEAT}")
    w(f"  After SHAP pre-filter         : {n_after_prefilter}  "
      f"(dropped {n_dropped_prefilter} noise features below SHAP={SHAP_THRESHOLD})")
    w(f"  Idea A final (standard RFE)   : {n_idea_a}  "
      f"(dropped {n_after_prefilter - n_idea_a} more)")
    w(f"  Idea B final (SHAP-guided RFE): {n_idea_b}  "
      f"(dropped {n_after_prefilter - n_idea_b} more)")

    w()
    w("SHAP FEATURE RANKING — TOP 15 (from baseline model)")
    w("-" * 50)
    w(f"  {'Rank':<5}  {'Feature Name':<25}  {'Mean |SHAP|':>12}  {'Status'}")
    w("  " + "-" * 55)
    for i, (_, row) in enumerate(shap_df.head(15).iterrows(), 1):
        in_a = row["feature_index"] in rfe_a_original
        in_b = row["feature_index"] in rfe_b_original
        status = []
        if in_a: status.append("IdeaA✓")
        if in_b: status.append("IdeaB✓")
        if not in_a and not in_b: status.append("dropped by both")
        w(f"  {i:<5}  {row['feature_name']:<25}  "
          f"{row['mean_abs_shap']:>12.4f}  {', '.join(status)}")

    w()
    w("IDEA A — SELECTED FEATURES (Standard RFE)")
    w("-" * 50)
    for i, idx in enumerate(
        sorted(rfe_a_original, key=lambda x: initial_shap_scores[x], reverse=True), 1
    ):
        w(f"  {i:2d}. {FNAMES[idx]:<28}  SHAP={initial_shap_scores[idx]:.4f}")

    w()
    w("IDEA B — SELECTED FEATURES (SHAP-Guided RFE)")
    w("-" * 50)
    for i, idx in enumerate(
        sorted(rfe_b_original, key=lambda x: initial_shap_scores[x], reverse=True), 1
    ):
        w(f"  {i:2d}. {FNAMES[idx]:<28}  SHAP={initial_shap_scores[idx]:.4f}")

    # Features in Idea B but NOT Idea A (SHAP-guided kept these, gain-score dropped)
    only_in_b = set(rfe_b_original) - set(rfe_a_original)
    only_in_a = set(rfe_a_original) - set(rfe_b_original)
    w()
    w("FEATURE SELECTION COMPARISON — IDEA A vs IDEA B")
    w("-" * 50)
    if only_in_b:
        w("  Features kept by Idea B but dropped by Idea A:")
        w("  (These are features SHAP-guided RFE valued that gain-score RFE missed)")
        for idx in only_in_b:
            w(f"    {FNAMES[idx]:<28}  SHAP={initial_shap_scores[idx]:.4f}")
    else:
        w("  Both methods selected the same features.")
    if only_in_a:
        w("  Features kept by Idea A but dropped by Idea B:")
        for idx in only_in_a:
            w(f"    {FNAMES[idx]:<28}  SHAP={initial_shap_scores[idx]:.4f}")

    w()
    w("ACCURACY RESULTS")
    w("-" * 72)
    w(f"  {'Model':<42}  {'Acc':>7}  {'F1':>7}  {'Rec':>7}  "
      f"{'AUC':>7}  {'FPR':>6}  {'FNR':>6}  {'Feat':>5}")
    w("-" * 72)

    # Experiment 11 baseline for reference
    w(f"  {'Exp11 Baseline (FeatureMLP 67f)':<42}  "
      f"{EXP11_BASELINE['accuracy']:>7.4f}  "
      f"{EXP11_BASELINE['f1']:>7.4f}  "
      f"{EXP11_BASELINE['recall']:>7.4f}  "
      f"{EXP11_BASELINE['roc_auc']:>7.4f}  "
      f"{'N/A':>6}  {'N/A':>6}  {67:>5}  ← Exp11 reference")

    for m, tag in [(m_base, "Baseline"), (m_a, "Idea A"), (m_b, "Idea B")]:
        vs = d(m["accuracy"], EXP11_BASELINE["accuracy"])
        w(f"  {m['label']:<42}  "
          f"{m['accuracy']:>7.4f}  "
          f"{m['f1']:>7.4f}  "
          f"{m['recall']:>7.4f}  "
          f"{m['roc_auc']:>7.4f}  "
          f"{m['false_positive_rate']:>6.4f}  "
          f"{m['false_negative_rate']:>6.4f}  "
          f"{m['n_features']:>5}  ← {vs} vs Exp11")

    w()
    w("CONFUSION MATRICES")
    w("-" * 50)
    for m, tag in [(m_base, "Baseline"), (m_a, "Idea A"), (m_b, "Idea B")]:
        w(f"\n  {tag} ({m['n_features']} features):")
        w(f"                    Pred Benign    Pred Phishing")
        w(f"  Actual Benign  {m['TN']:>14,}  {m['FP']:>14,}")
        w(f"  Actual Phishing{m['FN']:>14,}  {m['TP']:>14,}")
        w(f"  FPR={m['false_positive_rate']:.4f}  "
          f"FNR={m['false_negative_rate']:.4f}")

    w()
    w("CLASSIFICATION REPORTS")
    w("-" * 50)
    for m, tag in [(m_base, "Baseline"), (m_a, "Idea A"), (m_b, "Idea B")]:
        w(f"\n  {tag} — {m['n_features']} features:")
        for line in m["classification_report"].strip().split("\n"):
            w("  " + line)

    w()
    w("GAN EVASION TEST RESULTS")
    w("-" * 50)
    if gan.get("status") == "skipped":
        w("  GAN test skipped — adversarial_dataset.csv not found.")
        w(f"  Expected at: {ADV_CSV}")
        w("  Run train_binary_gan_adv.py (Experiment 8) first.")
    else:
        n_adv = gan["n_adversarial_samples"]
        w(f"  Adversarial samples tested : {n_adv:,}")
        w(f"  (All samples are phishing URLs disguised to look benign)")
        w()
        w(f"  {'Model':<42}  {'Evaded':>8}  {'Evasion%':>9}  {'Caught%':>8}")
        w("  " + "-" * 70)

        orig = 1.00
        w(f"  {'Original Exp8 (FeatureMLP, no defense)':<42}  "
          f"{int(orig*n_adv):>8,}  {orig*100:>8.2f}%  {(1-orig)*100:>7.2f}%")

        for key_e, key_n, label in [
            ("baseline_xgb_evasion", "baseline_evaded",
             f"Baseline XGBoost ({N_FEAT}f)"),
            ("idea_a_xgb_evasion", "idea_a_evaded",
             f"Idea A XGBoost ({n_idea_a}f)"),
            ("idea_b_xgb_evasion", "idea_b_evaded",
             f"Idea B XGBoost ({n_idea_b}f)"),
        ]:
            rate   = gan[key_e]
            evaded = gan[key_n]
            caught = 1.0 - rate
            w(f"  {label:<42}  "
              f"{evaded:>8,}  {rate*100:>8.2f}%  {caught*100:>7.2f}%")

        w()
        w("  INTERPRETATION:")
        w("  Lower evasion % = harder to fool = more robust model")
        w("  The GAN was trained against the original FeatureMLP.")
        w("  Changing the model type (XGBoost) and reducing features")
        w("  changes the decision boundary the GAN was optimised against.")
        best_evasion = min(
            gan["baseline_xgb_evasion"],
            gan["idea_a_xgb_evasion"],
            gan["idea_b_xgb_evasion"]
        )
        best_model = (
            f"Baseline ({N_FEAT}f)" if best_evasion == gan["baseline_xgb_evasion"]
            else f"Idea A ({n_idea_a}f)" if best_evasion == gan["idea_a_xgb_evasion"]
            else f"Idea B ({n_idea_b}f)"
        )
        w(f"  Most robust model: {best_model} "
          f"({best_evasion*100:.2f}% evasion)")

    w()
    w("CONCLUSION")
    w("-" * 50)
    # Find best accuracy
    best_acc_val  = max(m_base["accuracy"], m_a["accuracy"], m_b["accuracy"])
    best_acc_name = (
        f"Baseline ({N_FEAT}f)" if best_acc_val == m_base["accuracy"]
        else f"Idea A ({n_idea_a}f)" if best_acc_val == m_a["accuracy"]
        else f"Idea B ({n_idea_b}f)"
    )
    w(f"  Best accuracy model   : {best_acc_name}  ({best_acc_val:.4f})")
    w(f"  Feature reduction     : {N_FEAT} → {min(n_idea_a, n_idea_b)} features")
    w(f"  Accuracy vs Exp11     : {d(best_acc_val, EXP11_BASELINE['accuracy'])}")
    w()
    w("  KEY FINDING — IDEA A vs IDEA B:")
    if m_b["accuracy"] >= m_a["accuracy"]:
        diff = (m_b["accuracy"] - m_a["accuracy"]) * 100
        w(f"  Idea B (SHAP-guided) outperforms Idea A by {diff:.2f}%.")
        w("  SHAP-guided feature elimination preserved more predictive features")
        w("  than gain-score-based elimination, confirming our hypothesis that")
        w("  standard RFE undervalues binary security features.")
    else:
        diff = (m_a["accuracy"] - m_b["accuracy"]) * 100
        w(f"  Idea A (standard RFE) outperforms Idea B by {diff:.2f}%.")
        w("  On this dataset, XGBoost gain scores were sufficient for feature")
        w("  selection. The extra computation of SHAP-guided RFE did not yield")
        w("  additional benefit — an interesting finding in itself.")
    w()
    w("SAVED FILES")
    w("-" * 50)
    w(f"  {OUT_DIR}/")
    w(f"    metrics_baseline.json          <- Baseline accuracy metrics")
    w(f"    metrics_idea_a.json            <- Idea A accuracy metrics")
    w(f"    metrics_idea_b.json            <- Idea B accuracy metrics")
    w(f"    shap_feature_ranking.csv       <- All 67 features ranked by SHAP")
    w(f"    idea_a_rfe_log.csv             <- Standard RFE elimination order")
    w(f"    idea_b_shap_rfe_log.csv        <- SHAP-guided RFE elimination log")
    w(f"    idea_a_selected_features.json  <- Idea A final feature set")
    w(f"    idea_b_selected_features.json  <- Idea B final feature set")
    w(f"    models/xgb_baseline.pkl        <- Saved baseline XGBoost model")
    w(f"    models/xgb_idea_a.pkl          <- Saved Idea A XGBoost model")
    w(f"    models/xgb_idea_b.pkl          <- Saved Idea B XGBoost model")
    w(f"    EXPERIMENT_14_FINAL_REPORT.txt <- THIS FILE")
    w()
    w("=" * 72)
    w("  END OF EXPERIMENT 14")
    w("=" * 72)

    report_text = "\n".join(lines)
    report_path = os.path.join(OUT_DIR, "EXPERIMENT_14_FINAL_REPORT.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    # Save full summary JSON
    with open(os.path.join(OUT_DIR, "final_summary.json"), "w") as f:
        json.dump({
            "experiment":     14,
            "timestamp":      datetime.now().isoformat(),
            "n_original_features": N_FEAT,
            "n_prefilter":    n_after_prefilter,
            "n_idea_a":       n_idea_a,
            "n_idea_b":       n_idea_b,
            "exp11_baseline": EXP11_BASELINE,
            "baseline":       {k: v for k, v in m_base.items()
                               if k != "classification_report"},
            "idea_a":         {k: v for k, v in m_a.items()
                               if k != "classification_report"},
            "idea_b":         {k: v for k, v in m_b.items()
                               if k != "classification_report"},
            "gan_evasion":    gan,
        }, f, indent=2)

    log.info(report_text)
    log.info(f"\n  Report saved → {report_path}")
    log.info("  Experiment 14 complete.")


if __name__ == "__main__":
    main()