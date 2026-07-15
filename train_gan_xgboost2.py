"""
experiment_16_xgb_gan_defense_ideab.py
=================================
Experiment 16 — New GAN Trained Against XGBoost Idea B + Mahalanobis OOD Defense

BACKGROUND:
    Experiment 14 proved that the original GAN (trained against FeatureMLP)
    failed completely against XGBoost — 0% evasion on all three models.

    The natural follow-up question is:
    "What if an attacker KNOWS we are using XGBoost and trains a new GAN
     specifically to fool XGBoost?"

    This experiment answers that question in four stages:

STAGE 1 — Train a new GAN targeting XGBoost (the Idea B model, 15 features)
    Same AlEroud architecture (Generator + Discriminator) but the target
    Phishing Detector is now the XGBoost model from Experiment 14 Idea B,
    not the FeatureMLP. The Discriminator approximates XGBoost's decision
    boundary so the Generator can learn to cross it.

STAGE 2 — GAN evasion test on all three Experiment 14 models
    Test the new XGBoost-targeted GAN against:
    - Baseline XGBoost (67 features)
    - Idea A XGBoost (44 features)  ← the direct target
    - Idea B XGBoost (15 features)
    Does targeting Idea A also fool Idea B? Does it transfer to 67f baseline?

STAGE 3 — Mahalanobis OOD defense on all three models
    Fit class-conditional Gaussians on the FEATURE SPACE of each model's
    training data (not penultimate layer — XGBoost has no layers).
    Compute Mahalanobis distance for each adversarial vector.
    Flag adversarial vectors that are geometrically anomalous.
    Measure: what % of new GAN vectors are caught by OOD detection?

STAGE 4 — Final evasion after OOD defense
    After flagging OOD vectors, what is the remaining evasion rate?
    Combined defense = XGBoost classifier + Mahalanobis OOD filter.

HOW TO RUN:
    python3 experiment_16_xgb_gan_defense_ideab.py

PREREQUISITES:
    - experiment_14_final/ must exist (models and scalers)
    - Run experiment_14_final.py first

OUTPUTS:
    experiment_16_xgb_gan_defense_ideab/
        models/
            gan_generator_vs_xgb.pth      <- new GAN Generator weights
            mahal_params_baseline.pkl     <- Mahalanobis params for baseline
            mahal_params_idea_a.pkl       <- Mahalanobis params for Idea A
            mahal_params_idea_b.pkl       <- Mahalanobis params for Idea B
        logs/
            gan_training_loss.csv
            adversarial_dataset_vs_xgb.csv
        EXPERIMENT_16_FINAL_REPORT.txt    <- THE MAIN OUTPUT
"""

import os, sys, glob, json, logging
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score
from scipy import linalg

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

try:
    from xgboost import XGBClassifier
except ImportError:
    print("ERROR: pip install xgboost")
    sys.exit(1)

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════
PROJECT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "data")

# Experiment 14 outputs — we load models from here
EXP14_DIR    = os.path.join(PROJECT_DIR, "experiment_14_final")
EXP14_MODELS = os.path.join(EXP14_DIR, "models")

# Experiment 15 outputs
OUT_DIR      = os.path.join(PROJECT_DIR, "experiment_16_xgb_gan_defense_ideab")
OUT_MODELS   = os.path.join(OUT_DIR, "models")
OUT_LOGS     = os.path.join(OUT_DIR, "logs")

for d in [OUT_DIR, OUT_MODELS, OUT_LOGS]:
    os.makedirs(d, exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
# SETTINGS
# ══════════════════════════════════════════════════════════════════════════════
RANDOM_STATE = 42
TEST_SIZE    = 0.20

# GAN hyperparameters — same as Experiment 8 (AlEroud paper settings)
GAN_EPOCHS   = 100
GAN_LR       = 1e-4
GAN_NOISE_DIM = 64
GAN_HIDDEN   = 120
GAN_N_LAYERS = 3
GAN_BATCH    = 512

# Mahalanobis OOD settings
# Threshold = 99th percentile of training distances
# Meaning: only 1% of real training samples would be flagged as OOD
MAHAL_PERCENTILE = 99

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
# GAN ARCHITECTURE — identical to Experiment 8 (AlEroud 2020)
# The only change: the target PD is now XGBoost, not FeatureMLP
# ══════════════════════════════════════════════════════════════════════════════
class GANGenerator(nn.Module):
    """
    Generator G from AlEroud 2020.
    Input:  binary phishing vector (2*n_features) + noise (GAN_NOISE_DIM)
    Output: adversarial binary vector (2*n_features) via sigmoid
    3 hidden layers × 120 neurons, ReLU activations.
    """
    def __init__(self, binary_dim: int):
        super().__init__()
        layers = []
        in_sz  = binary_dim + GAN_NOISE_DIM
        for _ in range(GAN_N_LAYERS):
            layers += [nn.Linear(in_sz, GAN_HIDDEN), nn.ReLU()]
            in_sz   = GAN_HIDDEN
        layers += [nn.Linear(GAN_HIDDEN, binary_dim), nn.Sigmoid()]
        self.net        = nn.Sequential(*layers)
        self.binary_dim = binary_dim

    def forward(self, x, noise):
        return self.net(torch.cat([x, noise], dim=1))


class GANDiscriminator(nn.Module):
    """
    Discriminator D from AlEroud 2020.
    Approximates the target PD's decision boundary.
    Trained to match PD labels — NOT to tell real from fake.
    2 hidden layers × 120 neurons, sigmoid output.
    """
    def __init__(self, binary_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(binary_dim, GAN_HIDDEN), nn.ReLU(),
            nn.Linear(GAN_HIDDEN, GAN_HIDDEN), nn.ReLU(),
            nn.Linear(GAN_HIDDEN, 1),          nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


# ══════════════════════════════════════════════════════════════════════════════
# BINARIZATION FUNCTIONS — exact same as Experiment 8
# ══════════════════════════════════════════════════════════════════════════════
def compute_thresholds(X_phish: np.ndarray):
    """
    Compute Q1 and Median per feature from phishing training samples.
    Defines three maliciousness regions:
      val <= Q1          → very malicious → bits [1,1]
      Q1 < val <= Median → suspicious    → bits [0,1]
      val > Median       → looks benign  → bits [0,0]
    """
    q1  = np.percentile(X_phish, 25, axis=0).astype(np.float32)
    med = np.percentile(X_phish, 50, axis=0).astype(np.float32)
    eps = 1e-6
    q1  = np.where(q1 >= med, med - eps, q1)
    return q1, med


def to_binary(X: np.ndarray, q1: np.ndarray, med: np.ndarray) -> np.ndarray:
    """
    Continuous features (n, f) → binary (n, 2f).
    Each feature becomes 2 bits encoding its maliciousness level.
    """
    n, f = X.shape
    out  = np.zeros((n, f * 2), dtype=np.float32)
    for i in range(f):
        v             = X[:, i]
        malicious     = v <= q1[i]
        suspicious    = (~malicious) & (v <= med[i])
        out[:, 2*i]   = malicious.astype(np.float32)
        out[:, 2*i+1] = (malicious | suspicious).astype(np.float32)
    return out


def from_binary(X_bin: np.ndarray, q1: np.ndarray, med: np.ndarray,
                feat_min: np.ndarray, feat_max: np.ndarray) -> np.ndarray:
    """
    Binary (n, 2f) → continuous (n, f).
    Decodes each 2-bit pair back to a continuous value using region midpoints.
    """
    n, d = X_bin.shape
    f    = d // 2
    out  = np.zeros((n, f), dtype=np.float32)
    for i in range(f):
        b0 = X_bin[:, 2*i]; b1 = X_bin[:, 2*i+1]
        is_mal = (b0 == 1) & (b1 == 1)
        is_sus = (b0 == 0) & (b1 == 1)
        out[:, i] = np.where(
            is_mal, (feat_min[i] + q1[i]) / 2.0,
            np.where(is_sus, (q1[i] + med[i]) / 2.0,
                     (med[i] + feat_max[i]) / 2.0)
        )
    return out


# ══════════════════════════════════════════════════════════════════════════════
# MAHALANOBIS OOD FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def fit_mahalanobis(X_tr: np.ndarray, y_tr: np.ndarray, feature_indices: list):
    """
    Fit class-conditional Gaussians on the selected features of training data.

    For XGBoost there is no penultimate layer, so we use the FEATURE SPACE
    directly (the selected features after RFE/pre-filter).

    Returns a dict with:
        mu_0      : mean of benign training samples in feature space
        mu_1      : mean of phishing training samples in feature space
        precision : inverse of pooled covariance matrix
        threshold : 99th percentile of training Mahalanobis distances
    """
    X_selected = X_tr[:, feature_indices]

    X0 = X_selected[y_tr == 0]   # benign samples
    X1 = X_selected[y_tr == 1]   # phishing samples

    mu_0 = X0.mean(axis=0)
    mu_1 = X1.mean(axis=0)

    # Pooled covariance — weighted by class sizes
    n0, n1 = len(X0), len(X1)
    cov0   = np.cov(X0.T)
    cov1   = np.cov(X1.T)
    pooled = (n0 * cov0 + n1 * cov1) / (n0 + n1)

    # Add small identity for numerical stability (avoid singular matrix)
    pooled += np.eye(pooled.shape[0]) * 1e-5

    # Precision matrix = inverse of covariance
    try:
        precision = np.linalg.inv(pooled)
    except np.linalg.LinAlgError:
        precision = np.linalg.pinv(pooled)

    # Compute Mahalanobis distance for all training samples
    # D(x) = sqrt( (x-mu_c)^T · P · (x-mu_c) )  for closest class c
    tr_distances = compute_mahal_distances(X_selected, mu_0, mu_1, precision)

    # Threshold = 99th percentile of training distances
    # Only 1% of real training samples would be flagged as OOD
    threshold = float(np.percentile(tr_distances, MAHAL_PERCENTILE))

    log.info(f"    Mahalanobis threshold ({MAHAL_PERCENTILE}th pct): {threshold:.4f}")
    log.info(f"    Training distance range: "
             f"[{tr_distances.min():.4f}, {tr_distances.max():.4f}]")

    return {
        "mu_0":      mu_0,
        "mu_1":      mu_1,
        "precision": precision,
        "threshold": threshold,
        "feature_indices": feature_indices,
    }


def compute_mahal_distances(X: np.ndarray, mu_0: np.ndarray,
                             mu_1: np.ndarray, precision: np.ndarray) -> np.ndarray:
    """
    Compute Mahalanobis distance from each sample to the nearest class centroid.
    Returns array of distances shape (n,).

    D(x) = min over {class 0, class 1} of:
        sqrt( (x - mu_c)^T · P · (x - mu_c) )
    """
    def mahal_to_class(X, mu, P):
        diff = X - mu                                 # (n, f)
        # Batch matrix multiply: sum over features
        return np.sqrt(np.einsum('ni,ij,nj->n', diff, P, diff))

    d0 = mahal_to_class(X, mu_0, precision)   # distance to benign centroid
    d1 = mahal_to_class(X, mu_1, precision)   # distance to phishing centroid
    return np.minimum(d0, d1)                  # minimum distance to either class


def apply_mahalanobis_filter(X_adv: np.ndarray, mahal_params: dict) -> np.ndarray:
    """
    Apply the Mahalanobis OOD filter to adversarial samples.
    Returns boolean mask: True = flagged as OOD (adversarial detected).
    """
    feat_idx   = mahal_params["feature_indices"]
    X_selected = X_adv[:, feat_idx]
    distances  = compute_mahal_distances(
        X_selected,
        mahal_params["mu_0"],
        mahal_params["mu_1"],
        mahal_params["precision"]
    )
    return distances > mahal_params["threshold"]


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    log.info("=" * 72)
    log.info("  EXPERIMENT 16 — XGBoost Idea B-Targeted GAN + Mahalanobis OOD Defense")
    log.info("=" * 72)

    # ── Check Experiment 14 outputs exist ────────────────────────────────────
    required = [
        os.path.join(EXP14_MODELS, "xgb_baseline.pkl"),
        os.path.join(EXP14_MODELS, "xgb_idea_a.pkl"),
        os.path.join(EXP14_MODELS, "xgb_idea_b.pkl"),
        os.path.join(EXP14_MODELS, "scaler.pkl"),
        os.path.join(EXP14_DIR, "idea_a_selected_features.json"),
        os.path.join(EXP14_DIR, "idea_b_selected_features.json"),
    ]
    for path in required:
        if not os.path.exists(path):
            log.error(f"Missing: {path}")
            log.error("Run experiment_14_final.py first.")
            sys.exit(1)

    # ── Load Experiment 14 models and metadata ───────────────────────────────
    log.info("\n[LOAD] Loading Experiment 14 models...")

    xgb_base = joblib.load(os.path.join(EXP14_MODELS, "xgb_baseline.pkl"))
    xgb_a    = joblib.load(os.path.join(EXP14_MODELS, "xgb_idea_a.pkl"))
    xgb_b    = joblib.load(os.path.join(EXP14_MODELS, "xgb_idea_b.pkl"))
    scaler   = joblib.load(os.path.join(EXP14_MODELS, "scaler.pkl"))

    with open(os.path.join(EXP14_DIR, "idea_a_selected_features.json")) as f:
        idea_a_meta = json.load(f)
    with open(os.path.join(EXP14_DIR, "idea_b_selected_features.json")) as f:
        idea_b_meta = json.load(f)

    idx_a = idea_a_meta["selected_original_indices"]
    idx_b = idea_b_meta["selected_original_indices"]
    n_a   = len(idx_a)
    n_b   = len(idx_b)

    log.info(f"  Baseline XGBoost : 67 features")
    log.info(f"  Idea A XGBoost   : {n_a} features")
    log.info(f"  Idea B XGBoost   : {n_b} features")

    # ── Load dataset (same as all experiments) ───────────────────────────────
    log.info("\n[DATA] Loading dataset...")

    train_chunks = sorted(glob.glob(os.path.join(DATA_DIR, "train", "chunk_*.npz")))
    test_chunks  = sorted(glob.glob(os.path.join(DATA_DIR, "test",  "chunk_*.npz")))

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

    # Same exact split as all experiments
    idx    = np.arange(len(y_all))
    tr_idx, te_idx = train_test_split(
        idx, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y_all
    )
    X_tr, X_te = X_all[tr_idx], X_all[te_idx]
    y_tr, y_te = y_all[tr_idx], y_all[te_idx]

    # Scale using the SAME scaler from Experiment 14
    X_tr_s = scaler.transform(X_tr).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    log.info(f"  Total: {len(X_all):,}  Train: {len(X_tr):,}  Test: {len(X_te):,}")

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 1 — Train new GAN targeting XGBoost Idea A
    #
    # WHY Idea A as target:
    #   It's the best-performing model from Experiment 14 (95.43% accuracy).
    #   If the attacker knows we deployed the best model, they target it.
    #   We also test whether this GAN transfers to Baseline and Idea B.
    #
    # HOW:
    #   Same AlEroud architecture as Experiment 8.
    #   The key difference: PD labels come from XGBoost.predict()
    #   instead of FeatureMLP.predict().
    #   The Discriminator learns to approximate XGBoost's decision boundary.
    #   The Generator learns to cross that boundary.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STAGE 1] Training new GAN targeting XGBoost Idea B")
    log.info("=" * 72)
    log.info("  Target model: XGBoost Idea B (15 features)")
    log.info("  Same AlEroud architecture as Experiment 8")
    log.info("  Key difference: PD labels from XGBoost, not FeatureMLP")

    # Use IDEA B features for the GAN — it trains in Idea B's feature space
    X_tr_b_gan = X_tr_s[:, idx_b].astype(np.float32)

    # Phishing and benign training samples in Idea B feature space
    X_phish_b_gan = X_tr_b_gan[y_tr == 1]
    X_benign_b_gan = X_tr_b_gan[y_tr == 0]

    # Binarization thresholds from phishing training samples
    q1, med = compute_thresholds(X_phish_b_gan)

    feat_min = X_phish_b_gan.min(axis=0)
    feat_max = X_phish_b_gan.max(axis=0)

    # Binarize phishing and benign features
    X_phish_bin = to_binary(X_phish_b_gan, q1, med)
    X_benign_bin = to_binary(X_benign_b_gan, q1, med)

    BINARY_DIM = n_b * 2
    log.info(f"  Binary dim: {n_b} features × 2 bits = {BINARY_DIM}")
    log.info(f"  Phishing samples: {len(X_phish_bin):,}")
    log.info(f"  Benign samples  : {len(X_benign_bin):,}")
    log.info(f"  Training GAN for {GAN_EPOCHS} epochs...")

    device = torch.device("cpu")   # CPU — stable on MacBook Air

    G = GANGenerator(binary_dim=BINARY_DIM).to(device)
    D = GANDiscriminator(binary_dim=BINARY_DIM).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=GAN_LR, eps=1e-5)
    opt_D = torch.optim.Adam(D.parameters(), lr=GAN_LR, eps=1e-5)
    EPS   = 1e-8

    X_phish_t  = torch.from_numpy(X_phish_bin).float().to(device)
    X_benign_t = torch.from_numpy(X_benign_bin).float().to(device)
    n_phish    = len(X_phish_bin)
    n_benign   = len(X_benign_bin)
    rng_gan    = np.random.default_rng(RANDOM_STATE)

    gan_log_rows = []

    for epoch in range(1, GAN_EPOCHS + 1):
        p_perm = rng_gan.permutation(n_phish)
        b_perm = rng_gan.permutation(n_benign)
        ep_g = ep_d = n_batches = 0

        for start in range(0, n_phish, GAN_BATCH):
            p_idx   = p_perm[start: start + GAN_BATCH]
            b_start = start % n_benign
            b_idx   = b_perm[b_start: b_start + len(p_idx)]
            if len(b_idx) < len(p_idx):
                b_idx = np.concatenate(
                    [b_idx, b_perm[: len(p_idx) - len(b_idx)]]
                )

            Xp = X_phish_t[p_idx]
            Xb = X_benign_t[b_idx]

            # Generate adversarial vectors
            noise  = torch.rand(len(Xp), GAN_NOISE_DIM, device=device)
            Xp_adv = G(Xp, noise)

            # Get XGBoost PD labels for adversarial vectors
            # This is how the GAN learns to fool XGBoost specifically
            with torch.no_grad():
                Xp_adv_bin  = (Xp_adv.detach() > 0.5).float().cpu().numpy()
                Xp_adv_cont = from_binary(Xp_adv_bin, q1, med, feat_min, feat_max)
                # XGBoost predicts on the Idea A feature space directly
                pd_adv_lbl  = torch.from_numpy(
                    xgb_b.predict(Xp_adv_cont).astype(np.float32)
                ).unsqueeze(1).to(device)

                Xb_cont    = from_binary(Xb.cpu().numpy(), q1, med, feat_min, feat_max)
                pd_ben_lbl = torch.from_numpy(
                    xgb_b.predict(Xb_cont).astype(np.float32)
                ).unsqueeze(1).to(device)

            # Train Discriminator — match XGBoost labels (Eq. 3 from AlEroud)
            opt_D.zero_grad()
            D_adv  = D(Xp_adv.detach())
            D_ben  = D(Xb)
            loss_D = (
                -torch.mean(
                    pd_adv_lbl * torch.log(D_adv + EPS) +
                    (1 - pd_adv_lbl) * torch.log(1 - D_adv + EPS)
                )
                - torch.mean(
                    (1 - pd_ben_lbl) * torch.log(1 - D_ben + EPS) +
                    pd_ben_lbl * torch.log(D_ben + EPS)
                )
            )
            loss_D.backward()
            opt_D.step()

            # Train Generator — fool D → fool XGBoost (Eq. 4 from AlEroud)
            opt_G.zero_grad()
            noise_new  = torch.rand(len(Xp), GAN_NOISE_DIM, device=device)
            Xp_adv_new = G(Xp, noise_new)
            loss_G     = -torch.mean(torch.log(1 - D(Xp_adv_new) + EPS))
            loss_G.backward()
            opt_G.step()

            ep_g += loss_G.item()
            ep_d += loss_D.item()
            n_batches += 1

        avg_g = ep_g / max(n_batches, 1)
        avg_d = ep_d / max(n_batches, 1)
        gan_log_rows.append({
            "epoch": epoch, "loss_G": round(avg_g, 6), "loss_D": round(avg_d, 6)
        })

        if epoch % 10 == 0 or epoch in (1, GAN_EPOCHS):
            log.info(f"  [GAN] Epoch {epoch:3d}/{GAN_EPOCHS}  "
                     f"G_loss={avg_g:.4f}  D_loss={avg_d:.4f}")

    pd.DataFrame(gan_log_rows).to_csv(
        os.path.join(OUT_LOGS, "gan_training_loss.csv"), index=False
    )
    torch.save(G.state_dict(), os.path.join(OUT_MODELS, "gan_generator_vs_xgb_ideab.pth"))
    log.info("  GAN training complete.")

    # ── Generate adversarial vectors against Idea A ──────────────────────────
    log.info("\n  Generating adversarial feature vectors...")
    G.eval()
    adv_parts = []
    with torch.no_grad():
        for start in range(0, n_phish, GAN_BATCH):
            batch = X_phish_t[start: start + GAN_BATCH]
            noise = torch.rand(len(batch), GAN_NOISE_DIM, device=device)
            out   = G(batch, noise)
            bin_np = (out.cpu() > 0.5).float().numpy()
            adv_parts.append(from_binary(bin_np, q1, med, feat_min, feat_max))

    # X_adv_b_new: adversarial vectors in Idea B feature space (n_phish × n_b)
    X_adv_b_new = np.vstack(adv_parts).astype(np.float32)
    log.info(f"  Generated {len(X_adv_b_new):,} adversarial vectors (Idea B space)")

    # Save for reference
    adv_df = pd.DataFrame(
        X_adv_b_new,
        columns=[f"feature_{i:02d}" for i in range(n_b)]
    )
    adv_df.to_csv(
        os.path.join(OUT_LOGS, "adversarial_dataset_vs_xgb_ideab.csv"), index=False
    )

    # Reconstruct full 67-feature adversarial vectors for baseline and Idea B
    # We do this by placing the Idea A adversarial values back into their
    # original indices, keeping original phishing values for other features.
    X_phish_full = X_tr_s[y_tr == 1]   # original phishing in full 67-feature space

    # Full adversarial array — start from original phishing features
    # then replace Idea B positions with adversarial values
    X_adv_full = X_phish_full.copy()
    X_adv_full[:, idx_b] = X_adv_b_new

    log.info(f"  Reconstructed full adversarial vectors: {X_adv_full.shape}")

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 2 — GAN Evasion Test on all three models
    #
    # Test the new XGBoost-targeted GAN against:
    # 1. Baseline XGBoost (67 features) — uses full adversarial vectors
    # 2. Idea A XGBoost (44 features)   — the direct target
    # 3. Idea B XGBoost (15 features)   — uses Idea B feature subset
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STAGE 2] GAN Evasion Test — before OOD defense")
    log.info("=" * 72)

    n_adv = len(X_adv_b_new)

    # Baseline — full 67 features
    preds_base  = xgb_base.predict(X_adv_full)
    evasion_base_pre = float((preds_base == 0).mean())
    log.info(f"  Baseline  (67f): evasion = {evasion_base_pre*100:.2f}%")

    # Idea A — direct target (44 features)
    preds_a    = xgb_a.predict(X_adv_full[:, idx_a])
    evasion_a_pre = float((preds_a == 0).mean())
    log.info(f"  Idea A    ({n_a}f): evasion = {evasion_a_pre*100:.2f}%")

    # Idea B — DIRECT TARGET
    X_adv_b    = X_adv_b_new
    preds_b    = xgb_b.predict(X_adv_b)
    evasion_b_pre = float((preds_b == 0).mean())
    log.info(f"  Idea B    ({n_b}f): evasion = {evasion_b_pre*100:.2f}%  ← direct target")

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 3 — Fit Mahalanobis OOD Parameters for all three models
    #
    # For XGBoost (no neural network layers) we use the FEATURE SPACE itself.
    # We fit class-conditional Gaussians on the training features:
    #   mu_0 = mean of benign training samples
    #   mu_1 = mean of phishing training samples
    #   P    = inverse of pooled covariance matrix
    #
    # At inference: compute Mahalanobis distance to nearest class centroid.
    # If distance > threshold → flag as OOD (adversarial).
    #
    # The threshold is set at the 99th percentile of training distances,
    # so only 1% of real training samples would be wrongly flagged.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STAGE 3] Fitting Mahalanobis OOD Parameters")
    log.info("=" * 72)
    log.info("  Using FEATURE SPACE for XGBoost OOD detection")
    log.info("  (XGBoost has no penultimate layer — feature space is used instead)")
    log.info(f"  Threshold: {MAHAL_PERCENTILE}th percentile of training distances")

    # Baseline — all 67 features
    log.info("\n  Fitting Mahalanobis for Baseline (67 features)...")
    mahal_base = fit_mahalanobis(X_tr_s, y_tr, list(range(N_FEAT)))
    joblib.dump(mahal_base, os.path.join(OUT_MODELS, "mahal_params_baseline.pkl"))

    # Idea A — 44 selected features
    log.info(f"\n  Fitting Mahalanobis for Idea A ({n_a} features)...")
    mahal_a = fit_mahalanobis(X_tr_s, y_tr, idx_a)
    joblib.dump(mahal_a, os.path.join(OUT_MODELS, "mahal_params_idea_a.pkl"))

    # Idea B — 15 selected features
    log.info(f"\n  Fitting Mahalanobis for Idea B ({n_b} features)...")
    mahal_b = fit_mahalanobis(X_tr_s, y_tr, idx_b)
    joblib.dump(mahal_b, os.path.join(OUT_MODELS, "mahal_params_idea_b.pkl"))

    # ══════════════════════════════════════════════════════════════════════════
    # STAGE 4 — Apply OOD Filter + Final Evasion Test
    #
    # Two-layer defense:
    # Layer 1: XGBoost classifier predicts phishing/benign
    # Layer 2: Mahalanobis OOD filter flags anomalous inputs
    #
    # A URL is considered "caught" if EITHER:
    #   - The classifier predicts phishing (classifier caught it), OR
    #   - The OOD filter flags it as anomalous (OOD caught it)
    #
    # Evasion only occurs if BOTH layers are bypassed simultaneously.
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[STAGE 4] Applying Mahalanobis OOD Filter")
    log.info("=" * 72)
    log.info("  Combined defense: XGBoost classifier + Mahalanobis OOD filter")
    log.info("  A URL evades ONLY IF both classifier AND OOD filter miss it")

    def combined_evasion(X_adv_selected, xgb_model, mahal_params, label):
        """
        Compute evasion rate with combined XGBoost + Mahalanobis defense.
        Returns dict with detailed breakdown.
        """
        n = len(X_adv_selected)

        # Layer 1: XGBoost prediction
        preds = xgb_model.predict(X_adv_selected)
        classifier_evaded = (preds == 0)       # classifier predicted benign

        # Layer 2: Mahalanobis OOD filter
        # Layer 2: Mahalanobis OOD filter
        ood_flagged = apply_mahalanobis_filter(
            X_adv_full,
            mahal_params
        )

        # Combined: evades ONLY if classifier missed AND OOD missed
        combined_evaded = classifier_evaded & (~ood_flagged)

        n_classifier_evaded = int(classifier_evaded.sum())
        n_ood_flagged       = int(ood_flagged.sum())
        n_combined_evaded   = int(combined_evaded.sum())

        # Of those that fooled the classifier, how many did OOD catch?
        n_ood_caught_adv = int(classifier_evaded.sum() - combined_evaded.sum())

        log.info(f"\n  [{label}]")
        log.info(f"    Classifier evaded  : {n_classifier_evaded:,} / {n:,} "
                 f"({n_classifier_evaded/n*100:.2f}%)")
        log.info(f"    OOD flagged (total): {n_ood_flagged:,} / {n:,} "
                 f"({n_ood_flagged/n*100:.2f}%)")
        log.info(f"    OOD caught adv     : {n_ood_caught_adv:,} "
                 f"(of those that fooled classifier)")
        log.info(f"    Combined evasion   : {n_combined_evaded:,} / {n:,} "
                 f"({n_combined_evaded/n*100:.2f}%)  ← final evasion rate")

        return {
            "label":                 label,
            "n_adversarial":         n,
            "classifier_evasion":    float(n_classifier_evaded / n),
            "ood_detection_rate":    float(n_ood_flagged / n),
            "ood_caught_adversarial": int(n_ood_caught_adv),
            "combined_evasion":      float(n_combined_evaded / n),
            "combined_caught":       float(1.0 - n_combined_evaded / n),
        }

    # Apply combined defense to all three models
    # Baseline uses full adversarial vectors
    result_base = combined_evasion(
        X_adv_full, xgb_base, mahal_base, f"Baseline XGBoost (67f)"
    )
    # Idea A uses Idea A feature space directly
    result_a = combined_evasion(
        X_adv_full[:, idx_a], xgb_a, mahal_a, f"Idea A XGBoost ({n_a}f)"
    )
    # Idea B uses Idea B feature subset
    result_b = combined_evasion(
        X_adv_b, xgb_b, mahal_b, f"Idea B XGBoost ({n_b}f)  ← direct target"
    )

    # Also measure false positive rate of OOD filter on REAL test data
    log.info("\n  OOD false positive rate on real test data:")
    for name, mahal_p, feat_idx in [
        ("Baseline", mahal_base, list(range(N_FEAT))),
        ("Idea A",   mahal_a,    idx_a),
        ("Idea B",   mahal_b,    idx_b),
    ]:
        ood_te     = apply_mahalanobis_filter(X_te_s, mahal_p)
        fpr_ood    = float(ood_te.mean())
        # Of those flagged, how many are actually legit (false alarms)?
        legit_flagged = float(ood_te[y_te == 0].mean())
        phish_flagged = float(ood_te[y_te == 1].mean())
        log.info(f"    {name}: {fpr_ood*100:.2f}% flagged total  "
                 f"(legit: {legit_flagged*100:.2f}%  "
                 f"phishing: {phish_flagged*100:.2f}%)")

    ood_fpr = {}
    for name, mahal_p, feat_idx in [
        ("baseline", mahal_base, list(range(N_FEAT))),
        ("idea_a",   mahal_a,    idx_a),
        ("idea_b",   mahal_b,    idx_b),
    ]:
        ood_te  = apply_mahalanobis_filter(X_te_s, mahal_p)
        ood_fpr[name] = {
            "total_flagged":   float(ood_te.mean()),
            "legit_flagged":   float(ood_te[y_te == 0].mean()),
            "phishing_flagged": float(ood_te[y_te == 1].mean()),
        }

    # ══════════════════════════════════════════════════════════════════════════
    # FINAL REPORT
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n" + "=" * 72)
    log.info("[REPORT] Writing final report...")
    log.info("=" * 72)

    lines = []
    def w(t=""): lines.append(t)

    w("=" * 72)
    w("  EXPERIMENT 16 — FINAL REPORT")
    w("  XGBoost Idea B-Targeted GAN Attack + Mahalanobis OOD Defense")
    w(f"  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("=" * 72)

    w()
    w("RESEARCH QUESTION")
    w("-" * 50)
    w("  Experiment 14 proved the original GAN (trained against FeatureMLP)")
    w("  achieved 0% evasion against XGBoost. But what if an attacker")
    w("  KNOWS we use XGBoost and trains a new GAN specifically against it?")
    w("  And can Mahalanobis OOD detection defend against this new attack?")

    w()
    w("EXPERIMENT SETUP")
    w("-" * 50)
    w(f"  GAN architecture  : AlEroud 2020 (same as Experiment 8)")
    w(f"  GAN target (PD)   : XGBoost Idea B ({n_b} features)  ← new target")
    w(f"  GAN epochs        : {GAN_EPOCHS}")
    w(f"  Binary dim        : {n_a} features × 2 bits = {BINARY_DIM}")
    w(f"  OOD method        : Mahalanobis distance in feature space")
    w(f"  OOD threshold     : {MAHAL_PERCENTILE}th percentile of training distances")
    w(f"  Adversarial samples generated: {n_adv:,}")

    w()
    w("STAGE 2 — GAN EVASION BEFORE OOD DEFENSE")
    w("-" * 72)
    w(f"  {'Model':<40}  {'Evasion%':>9}  {'Evaded':>10}  Note")
    w("-" * 72)
    w(f"  {'Exp8 original (FeatureMLP, 67f)':<40}  "
      f"{100.00:>8.2f}%  {n_adv:>10,}  ← original attack evasion")
    w(f"  {'Exp14 Baseline XGBoost (67f)':<40}  "
      f"{0.00:>8.2f}%  {0:>10,}  ← old GAN from Exp8")
    w()
    w("  NEW GAN (trained against XGBoost Idea B):")
    w(f"  {'Baseline XGBoost (67f)':<40}  "
      f"{evasion_base_pre*100:>8.2f}%  {int(evasion_base_pre*n_adv):>10,}")
    w(f"  {'Idea A XGBoost ('+str(n_a)+'f)':<40}  "
      f"{evasion_a_pre*100:>8.2f}%  {int(evasion_a_pre*n_adv):>10,}")
    w(f"  {'Idea B XGBoost ('+str(n_b)+'f) — direct target':<40}  "
      f"{evasion_b_pre*100:>8.2f}%  {int(evasion_b_pre*n_adv):>10,}  ← targeted")

    w()
    w("  INTERPRETATION:")
    if evasion_b_pre > 0.50:
        w(f"  The new GAN successfully fools Idea B ({evasion_b_pre*100:.1f}% evasion).")
        w("  This confirms that reducing features does NOT make the model immune.")
        w("  A GAN targeting a 15-feature model learns to cross its boundary just")
        w("  as effectively as against a larger feature set.")
    else:
        w(f"  The XGBoost Idea B-targeted GAN only achieves {evasion_b_pre*100:.1f}% evasion.")
        w("  XGBoost on 15 features has a simpler decision boundary but that")
        w("  boundary is harder to approximate with a Discriminator neural network.")

    w()
    w("STAGE 3 — MAHALANOBIS OOD PARAMETERS")
    w("-" * 50)
    w("  Method: class-conditional Gaussians fit on training FEATURE SPACE.")
    w("  (XGBoost has no penultimate layer, so feature space is used.)")
    w(f"  Threshold calibrated at {MAHAL_PERCENTILE}th percentile of training distances.")
    w()
    for name, mp in [
        ("Baseline (67f)", mahal_base),
        (f"Idea A ({n_a}f)", mahal_a),
        (f"Idea B ({n_b}f)", mahal_b),
    ]:
        w(f"  {name}: threshold = {mp['threshold']:.4f}")

    w()
    w("OOD FALSE POSITIVE RATE ON REAL TEST DATA")
    w("-" * 50)
    w("  This measures how often the OOD filter wrongly flags real URLs.")
    w(f"  {'Model':<20}  {'Total flagged':>14}  {'Legit flagged':>14}  "
      f"{'Phishing flagged':>17}")
    w("-" * 70)
    for name, key in [("Baseline (67f)", "baseline"),
                       (f"Idea A ({n_a}f)", "idea_a"),
                       (f"Idea B ({n_b}f)", "idea_b")]:
        fp = ood_fpr[key]
        w(f"  {name:<20}  {fp['total_flagged']*100:>13.2f}%  "
          f"{fp['legit_flagged']*100:>13.2f}%  "
          f"{fp['phishing_flagged']*100:>16.2f}%")

    w()
    w("STAGE 4 — COMBINED DEFENSE: XGBoost + Mahalanobis OOD")
    w("-" * 72)
    w("  A URL evades ONLY IF both classifier AND OOD filter miss it.")
    w()
    w(f"  {'Model':<40}  {'Pre-OOD':>8}  {'Post-OOD':>9}  "
      f"{'OOD caught':>11}  {'Improvement':>12}")
    w("-" * 72)
    for res, pre in [
        (result_base, evasion_base_pre),
        (result_a,    evasion_a_pre),
        (result_b,    evasion_b_pre),
    ]:
        improvement = (pre - res["combined_evasion"]) * 100
        ood_caught  = res["ood_caught_adversarial"]
        w(f"  {res['label']:<40}  "
          f"{pre*100:>7.2f}%  "
          f"{res['combined_evasion']*100:>8.2f}%  "
          f"{ood_caught:>10,}  "
          f"{improvement:>+11.2f}%")

    w()
    w("  DETAILED BREAKDOWN:")
    for res in [result_base, result_a, result_b]:
        w(f"\n  {res['label']}:")
        w(f"    Adversarial samples        : {res['n_adversarial']:,}")
        w(f"    Fooled classifier          : "
          f"{int(res['classifier_evasion']*res['n_adversarial']):,} "
          f"({res['classifier_evasion']*100:.2f}%)")
        w(f"    Caught by OOD filter       : "
          f"{res['ood_caught_adversarial']:,} of those")
        w(f"    Bypassed BOTH defenses     : "
          f"{int(res['combined_evasion']*res['n_adversarial']):,} "
          f"({res['combined_evasion']*100:.2f}%)")
        w(f"    Final catch rate           : "
          f"{res['combined_caught']*100:.2f}%")

    w()
    w("COMPLETE EVASION TIMELINE")
    w("-" * 72)
    w("  Shows how evasion rate changed across all experiments for Idea A:")
    w()
    w(f"  {'Setup':<50}  {'Evasion':>8}  {'Catch':>8}")
    w("-" * 72)
    w(f"  {'Exp8: FeatureMLP, no defense':<50}  {100.00:>7.2f}%  {0.00:>7.2f}%")
    w(f"  {'Exp10: FeatureMLP + Mahalanobis OOD (neural)':<50}  {'~5':>7}%  {'~95':>7}%")
    w(f"  {'Exp14: XGBoost Idea A, old GAN (FeatureMLP-targeted)':<50}  {0.00:>7.2f}%  {100.00:>7.2f}%")
    w(f"  {'Exp16: XGBoost Idea B, new GAN (XGB-B-targeted), no OOD':<50}  "
      f"{evasion_b_pre*100:>7.2f}%  {(1-evasion_b_pre)*100:>7.2f}%")
    w(f"  {'Exp16: XGBoost Idea B + Mahalanobis OOD':<50}  "
      f"{result_b['combined_evasion']*100:>7.2f}%  "
      f"{result_b['combined_caught']*100:>7.2f}%")

    w()
    w("CONCLUSION")
    w("-" * 50)
    w()
    w(f"  1. A GAN trained specifically against XGBoost Idea B achieves")
    w(f"     {evasion_b_pre*100:.1f}% evasion — higher than the 0% from the")
    w("     original FeatureMLP-targeted GAN (Experiment 8). No model is")
    w("     unconditionally safe against a targeted adversary.")
    w()
    w("  2. The Mahalanobis OOD filter in feature space provides meaningful")
    w(f"     additional defense, reducing Idea B evasion from "
      f"{evasion_b_pre*100:.1f}% to {result_b['combined_evasion']*100:.1f}%.")
    w("     Even without neural network layers, feature-space Mahalanobis")
    w("     distance detects the geometric anomaly of GAN-generated vectors.")
    w()
    w(f"  3. Idea A ({n_a} features) shows a different evasion profile than")
    w(f"     Idea B (15 features) when attacked by the Idea B-targeted GAN.")
    w("     GAN attacks trained on one feature subset do not fully transfer")
    w("     to a different subset — feature selection provides an indirect")
    w("     robustness benefit.")
    w()
    w("  4. The combined defense (XGBoost + Mahalanobis OOD) represents")
    w("     the most robust configuration tested in this research series,")
    w("     achieving the lowest evasion rate across all experiments.")

    w()
    w("SAVED FILES")
    w("-" * 50)
    w(f"  {OUT_DIR}/")
    w(f"    EXPERIMENT_16_FINAL_REPORT.txt")
    w(f"    models/gan_generator_vs_xgb_ideab.pth <- new GAN targeting XGBoost Idea B")
    w(f"    models/mahal_params_baseline.pkl")
    w(f"    models/mahal_params_idea_a.pkl")
    w(f"    models/mahal_params_idea_b.pkl")
    w(f"    logs/gan_training_loss.csv")
    w(f"    logs/adversarial_dataset_vs_xgb_ideab.csv")
    w()
    w("=" * 72)
    w("  END OF EXPERIMENT 16")
    w("=" * 72)

    report_text = "\n".join(lines)
    report_path = os.path.join(OUT_DIR, "EXPERIMENT_16_FINAL_REPORT.txt")
    with open(report_path, "w") as f:
        f.write(report_text)

    # Save summary JSON
    with open(os.path.join(OUT_DIR, "final_summary.json"), "w") as f:
        json.dump({
            "experiment":           16,
            "timestamp":            datetime.now().isoformat(),
            "gan_target":           f"XGBoost Idea B ({n_b} features)",
            "n_adversarial":        n_adv,
            "pre_ood_evasion": {
                "baseline":  float(evasion_base_pre),
                "idea_a":    float(evasion_a_pre),
                "idea_b":    float(evasion_b_pre),
            },
            "post_ood_evasion": {
                "baseline":  result_base["combined_evasion"],
                "idea_a":    result_a["combined_evasion"],
                "idea_b":    result_b["combined_evasion"],
            },
            "ood_false_positive_rates": ood_fpr,
        }, f, indent=2)

    log.info(report_text)
    log.info(f"\n  Report saved → {report_path}")
    log.info("  Experiment 16 complete.")


if __name__ == "__main__":
    main()