import os
import glob
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "data")
SCALER_PATH = os.path.join(PROJECT_DIR, "phishphresh", "multiclass_brand", "models", "scaler.pkl")
MODEL_PATH = os.path.join(PROJECT_DIR, "binary_mahalanobis_ood", "models", "feature_mlp.pth")
OUT_DIR = os.path.join(PROJECT_DIR, "experiment_11_baseline")

os.makedirs(OUT_DIR, exist_ok=True)

class FeatureMLP(nn.Module):
    def __init__(self, in_dim=67, hidden=[256, 128, 64], dropout=0.3):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(prev, 2)

    def forward(self, x):
        return self.head(self.backbone(x))

def main():
    print("Starting baseline evaluation...")
    
    train_chunks = sorted(glob.glob(os.path.join(DATA_DIR, "train", "chunk_*.npz")))
    test_chunks = sorted(glob.glob(os.path.join(DATA_DIR, "test", "chunk_*.npz")))
    
    print(f"Found {len(train_chunks)} train chunks and {len(test_chunks)} test chunks.")

    feat_parts = []
    tgt_parts = []
    
    for chunk in train_chunks + test_chunks:
        d = np.load(chunk, allow_pickle=True)
        feat_parts.append(d["features"])
        tgt_parts.extend(d["targets"].tolist())

    print("Data loaded. Processing arrays...")
    X_all = np.vstack(feat_parts).astype(np.float32)
    y_all = np.array([0 if str(t or "").strip() == "" else 1 for t in tgt_parts], dtype=np.int64)

    idx = np.arange(len(y_all))
    _, te_idx = train_test_split(idx, test_size=0.20, random_state=42, stratify=y_all)

    Xf_te = X_all[te_idx]
    y_te = y_all[te_idx]

    print("Loading scaler and transforming data...")
    scaler = joblib.load(SCALER_PATH)
    Xf_te_s = scaler.transform(Xf_te).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading model weights...")
    model = FeatureMLP(in_dim=X_all.shape[1]).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    batch_size = 512
    all_preds = []
    all_probs = []

    print("Running inference on the test set...")
    with torch.no_grad():
        for i in range(0, len(Xf_te_s), batch_size):
            xb = torch.from_numpy(Xf_te_s[i:i+batch_size]).to(device)
            logits = model(xb)
            probs = F.softmax(logits, dim=1)
            all_probs.extend(probs[:, 1].cpu().numpy().tolist())
            all_preds.extend(logits.argmax(1).cpu().numpy().tolist())

    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    print("Computing metrics...")
    acc = accuracy_score(y_te, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(y_te, all_preds, average="binary")
    auc = roc_auc_score(y_te, all_probs)
    cm = confusion_matrix(y_te, all_preds)
    report = classification_report(y_te, all_preds, target_names=["Benign", "Phishing"])

    metrics = {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "roc_auc": float(auc)
    }

    print("Saving artifacts...")
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    pd.DataFrame(
        cm, 
        index=["Actual_Benign", "Actual_Phishing"], 
        columns=["Pred_Benign", "Pred_Phishing"]
    ).to_csv(os.path.join(OUT_DIR, "confusion_matrix.csv"))
    
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("Experiment 11 Baseline Evaluation Report\n")
        f.write("========================================\n")
        f.write(f"Accuracy: {acc:.4f}\n")
        f.write(f"ROC-AUC:  {auc:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    print(f"Execution complete. Results saved in {OUT_DIR}")

if __name__ == "__main__":
    main()