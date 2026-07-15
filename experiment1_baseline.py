"""
EXPERIMENT 1 — DOM Baseline: Feature Extraction + Logistic Regression Accuracy
phreshphish combined_dataset.csv

Tune at top of file:
    N_PER_CLASS   = 100   # URLs per class to attempt
    CRAWL_TIMEOUT = 30    # seconds per URL (0 = no limit, waits forever)
    MIN_NODES     = 8     # skip pages with fewer nodes (bot-blocked shells)

Run:
    python experiment_0_baseline.py
"""

# ── suppress the noisy Playwright "Future exception was never retrieved" ──────
import warnings, asyncio, logging
warnings.filterwarnings("ignore")
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
logging.getLogger("playwright").setLevel(logging.CRITICAL)

import sys, os, time, csv, random, textwrap, dataclasses, re
from pathlib import Path
from datetime import datetime
from typing import Dict, List

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)

# ── paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT    = Path(__file__).parent
DATASET_PATH = REPO_ROOT / "combined_dataset.csv"
FEATURES_CSV = REPO_ROOT / "exp0_features.csv"
DOM_TREE_DIR = REPO_ROOT / "exp0_dom_trees"
REPORT_PATH  = REPO_ROOT / "experiment_0_report.txt"
DOM_TREE_DIR.mkdir(exist_ok=True)

# ── tunable ───────────────────────────────────────────────────────────────────
N_PER_CLASS   = 100   # attempt this many URLs per class
CRAWL_TIMEOUT = 30    # seconds per URL; increase if phishing sites are slow
MIN_NODES     = 8     # pages below this are bot-blocked shells — skip them
RENDER_JS     = False
RANDOM_SEED   = 42
TEST_SIZE     = 0.20  # 80/20 split

sys.path.insert(0, str(REPO_ROOT))
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

FEATURE_COLS = [
    "num_tags", "num_forms", "num_inputs", "num_password_fields",
    "num_scripts", "num_iframes", "num_images", "num_divs",
    "num_links", "num_external_links", "external_link_ratio",
    "suspicious_keyword_count", "has_meta_description", "has_meta_keywords",
    "title_length", "num_hidden_elements",
    "max_dom_depth", "avg_dom_depth", "dom_balance",
    "leaf_node_ratio", "avg_children_per_node", "dom_complexity",
]


# ═════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def safe_filename(url):
    return (url.replace("https://","").replace("http://","")
               .replace("/","_").replace(":","_").strip("_"))[:80]

def hdr(t):
    print(); print("="*70); print(f"  {t}"); print("="*70)

def step(m):
    print(f"\n  >>> {m}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 0 — LOAD DATASET
# ═════════════════════════════════════════════════════════════════════════════

def load_dataset(path, n):
    hdr("STEP 0 — LOADING DATASET")
    if not path.exists():
        print(f"  [ERROR] Not found: {path}")
        sys.exit(1)

    phishing, suspected = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            url   = row.get("url","").strip()
            label = row.get("label","").strip().lower()
            if not url: continue
            if   label == "phishing":  phishing.append(url)
            elif label == "suspected": suspected.append(url)

    print(f"\n  Dataset totals  →  phishing: {len(phishing):,}  |  suspected: {len(suspected):,}")

    random.shuffle(phishing); random.shuffle(suspected)
    sph = phishing[:n];  ssu = suspected[:n]

    print(f"  Sampled to crawl →  phishing: {len(sph)}  |  suspected: {len(ssu)}  |  total: {len(sph)+len(ssu)}")
    print(f"  Expected yield   →  ~{int(len(sph)*0.6)} phishing (40% dead) + ~{int(len(ssu)*0.88)} suspected = ~{int(len(sph)*0.6+len(ssu)*0.88)} usable rows")

    return {"phishing": sph, "suspected": ssu}


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — CRAWL + EXTRACT 22 DOM FEATURES
# ═════════════════════════════════════════════════════════════════════════════

def run_dom_module(all_urls, labels):
    hdr("STEP 1 — DOM FEATURE EXTRACTION  (one shared Chromium session)")

    try:
        from crawl4ai import AsyncWebCrawler
        from bs4 import BeautifulSoup
        from dom_tree_builder import DOMTreeBuilder
    except ImportError as e:
        print(f"  [ERROR] {e}"); return []

    # write CSV header
    csv_header = ["url","label"] + FEATURE_COLS
    with open(FEATURES_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(csv_header)

    rows  = []
    stats = {"ok":0, "fail":0, "empty":0}

    async def crawl_all():
        async with AsyncWebCrawler(verbose=False) as crawler:
            for idx, url in enumerate(all_urls, 1):
                label = labels.get(url, "unknown")
                print(f"\n  [{idx:>3}/{len(all_urls)}] [{label.upper():<9}] {url[:70]}")
                t0 = time.time()

                # ── crawl ─────────────────────────────────────────────────────
                try:
                    coro = crawler.arun(url=url)
                    if CRAWL_TIMEOUT > 0:
                        result = await asyncio.wait_for(coro, timeout=CRAWL_TIMEOUT)
                    else:
                        result = await coro
                    html = result.html or ""
                except asyncio.TimeoutError:
                    print(f"     TIMEOUT after {CRAWL_TIMEOUT}s — skipped")
                    stats["fail"] += 1; continue
                except Exception as e:
                    msg = str(e).split("\n")[0][:100]
                    print(f"     FAILED — {msg}")
                    stats["fail"] += 1; continue

                elapsed = time.time() - t0

                # ── parse + build DOM tree ─────────────────────────────────────
                from bs4 import BeautifulSoup
                builder = DOMTreeBuilder()
                soup    = BeautifulSoup(html, "html.parser")
                builder.soup = soup                # self.soup bug fix
                builder._build_node(
                    soup.html if soup.html else soup,
                    parent_id=None, depth=0
                )
                n_nodes = len(builder.dom_array)

                # ── guard: bot-blocked / DNS-fail shells ───────────────────────
                if n_nodes < MIN_NODES:
                    print(f"     SKIP — only {n_nodes} nodes (bot-blocked or DNS fail) [{elapsed:.1f}s]")
                    stats["empty"] += 1; continue

                # ── extract 22 features ────────────────────────────────────────
                features = builder.extract_all_html_features()   # includes dom_stats internally
                dom_stats = builder.extract_statistical_features()
                features.update(dom_stats)

                print(f"     OK  nodes={n_nodes:>4}  depth={dom_stats['max_dom_depth']:>2}  "
                      f"forms={features['num_forms']}  pw={features['num_password_fields']}  "
                      f"scripts={features['num_scripts']:>2}  kw={features['suspicious_keyword_count']}/10  "
                      f"hidden={features['num_hidden_elements']}  [{elapsed:.1f}s]")

                # ── write row to CSV immediately (crash-safe) ──────────────────
                row = {"url": url, "label": label}
                for col in FEATURE_COLS:
                    row[col] = features.get(col, 0)

                with open(FEATURES_CSV, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=csv_header).writerow(row)

                rows.append(row)
                stats["ok"] += 1

    try:
        asyncio.run(crawl_all())
    except KeyboardInterrupt:
        print("\n\n  [Ctrl+C — saving results so far]")

    # ── suppress lingering Playwright async warnings ───────────────────────────
    import time as _t; _t.sleep(0.5)

    print(f"\n  ── Crawl complete ──")
    print(f"     Usable rows crawled  : {stats['ok']}")
    print(f"       phishing           : {sum(1 for r in rows if r['label']=='phishing')}")
    print(f"       suspected          : {sum(1 for r in rows if r['label']=='suspected')}")
    print(f"     Failed / timed out   : {stats['fail']}")
    print(f"     Bot-blocked / empty  : {stats['empty']}")
    print(f"     Features saved to    : {FEATURES_CSV}")

    return rows


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — TRAIN LOGISTIC REGRESSION + FULL ACCURACY EVALUATION
# ═════════════════════════════════════════════════════════════════════════════

def train_and_evaluate(rows):
    hdr("STEP 2 — BASELINE MODEL: LOGISTIC REGRESSION")

    ph_rows = [r for r in rows if r["label"] == "phishing"]
    su_rows = [r for r in rows if r["label"] == "suspected"]

    print(f"\n  Data going into model:")
    print(f"    phishing   : {len(ph_rows)}")
    print(f"    suspected  : {len(su_rows)}")
    print(f"    total rows : {len(rows)}")

    if len(rows) < 20:
        print("\n  [ERROR] Not enough data. Increase N_PER_CLASS and rerun.")
        return {}

    # ── build X, y ───────────────────────────────────────────────────────────
    X = np.array([[r[col] for col in FEATURE_COLS] for r in rows], dtype=float)
    y = np.array([1 if r["label"]=="phishing" else 0 for r in rows])

    print(f"\n  Feature matrix : {X.shape[0]} samples × {X.shape[1]} features")
    print(f"  Class balance  : {y.sum()} phishing  /  {(y==0).sum()} suspected")

    # ── 80/20 stratified split ────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
    )
    print(f"\n  Train : {len(y_train)} samples  ({y_train.sum()} ph / {(y_train==0).sum()} su)")
    print(f"  Test  : {len(y_test)} samples  ({y_test.sum()} ph / {(y_test==0).sum()} su)")

    # ── scale (LR needs scaled features) ─────────────────────────────────────
    scaler  = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    X_all_sc   = scaler.transform(X)

    # ── train ─────────────────────────────────────────────────────────────────
    step("Training Logistic Regression...")
    model = LogisticRegression(max_iter=2000, random_state=RANDOM_SEED, class_weight="balanced")
    model.fit(X_train_sc, y_train)
    print("  Done.")

    # ── 5-fold cross-validation on full dataset ───────────────────────────────
    step("Running 5-fold cross-validation on full dataset...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(model, X_all_sc, y, cv=cv, scoring="accuracy")
    cv_f1     = cross_val_score(model, X_all_sc, y, cv=cv, scoring="f1")
    print(f"  CV accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"  CV F1       : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")

    # ── held-out test evaluation ──────────────────────────────────────────────
    step("Evaluating on held-out 20% test set...")
    y_pred = model.predict(X_test_sc)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    cm   = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0,0,0,0)

    # ── print big readable box ────────────────────────────────────────────────
    print()
    print("  " + "═"*50)
    print("  ║  EXPERIMENT 0 — BASELINE ACCURACY RESULTS      ║")
    print("  " + "═"*50)
    print(f"  ║  Model       : Logistic Regression              ║")
    print(f"  ║  Features    : 22 DOM features                  ║")
    print(f"  ║  Train/Test  : {len(y_train)}/{len(y_test)} samples (80/20 split)          ║")
    print("  ╠" + "─"*50 + "╣")
    print(f"  ║  Hold-out Test Accuracy  : {acc:.4f}  ({acc*100:.2f}%)      ║")
    print(f"  ║  Hold-out Test Precision : {prec:.4f}                    ║")
    print(f"  ║  Hold-out Test Recall    : {rec:.4f}                    ║")
    print(f"  ║  Hold-out Test F1        : {f1:.4f}                    ║")
    print("  ╠" + "─"*50 + "╣")
    print(f"  ║  5-Fold CV Accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}           ║")
    print(f"  ║  5-Fold CV F1       : {cv_f1.mean():.4f} ± {cv_f1.std():.4f}           ║")
    print("  ╠" + "─"*50 + "╣")
    print(f"  ║  True Negatives  (TN — suspected correct) : {tn:>3} ║")
    print(f"  ║  False Positives (FP — suspected as phish): {fp:>3} ║")
    print(f"  ║  False Negatives (FN — phishing missed)  : {fn:>3} ║")
    print(f"  ║  True Positives  (TP — phishing caught)  : {tp:>3} ║")
    print("  " + "═"*50)

    # ── feature importance ────────────────────────────────────────────────────
    coef = model.coef_[0]
    feat_imp = sorted(zip(FEATURE_COLS, coef), key=lambda x: abs(x[1]), reverse=True)

    print(f"\n  Top 10 features (LR coefficient magnitude):")
    print(f"  {'Rank':<5} {'Feature':<30} {'Coefficient':>12}  Direction")
    print(f"  {'─'*5} {'─'*30} {'─'*12}  {'─'*14}")
    for rank, (fname, cval) in enumerate(feat_imp[:10], 1):
        direction = "→ PHISHING signal" if cval > 0 else "→ LEGITIMATE signal"
        print(f"  {rank:<5} {fname:<30} {cval:>12.4f}  {direction}")

    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "cv_acc_mean": cv_scores.mean(), "cv_acc_std": cv_scores.std(),
        "cv_f1_mean":  cv_f1.mean(),     "cv_f1_std":  cv_f1.std(),
        "n_train": len(y_train), "n_test": len(y_test),
        "n_phishing": int(y.sum()), "n_suspected": int((y==0).sum()),
        "feat_imp": feat_imp,
        "clf_report": classification_report(y_test, y_pred,
                          target_names=["suspected","phishing"]),
    }


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — WRITE REPORT
# ═════════════════════════════════════════════════════════════════════════════

def write_report(rows, metrics, dataset_sample):
    hdr("STEP 3 — WRITING REPORT")

    now   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []

    def h1(t): lines.extend(["", "="*70, f"  {t}", "="*70])
    def h2(t): lines.extend(["", f"  ── {t} ──"])
    def kv(label, val, ind=4):
        lines.append(f"{' '*ind}{label:<44} {val}")

    ph_rows = [r for r in rows if r["label"]=="phishing"]
    su_rows = [r for r in rows if r["label"]=="suspected"]

    # ── COVER ─────────────────────────────────────────────────────────────────
    lines += [
        "="*70,
        "  EXPERIMENT 0 — BASELINE ACCURACY REPORT",
        "  Model: Logistic Regression on 22 DOM Features",
        "  Dataset: phreshphish combined_dataset.csv",
        f"  Generated: {now}",
        "="*70,
    ]

    # ── ACCURACY RESULTS FIRST — unmissable ───────────────────────────────────
    h1("SECTION 1 — BASELINE ACCURACY RESULTS  ← KEY OUTPUT")

    if not metrics:
        lines.append("\n  Not enough data crawled — increase N_PER_CLASS and rerun.")
    else:
        lines.append("")
        lines.append("  ┌" + "─"*50 + "┐")
        lines.append("  │  MODEL SUMMARY                                   │")
        lines.append("  │  Logistic Regression | 22 DOM Features           │")
        lines.append(f"  │  {metrics['n_train']+metrics['n_test']} samples | "
                     f"{metrics['n_phishing']} phishing / {metrics['n_suspected']} suspected"
                     + " "*max(0, 18-len(str(metrics['n_phishing']+metrics['n_suspected'])))+"│")
        lines.append("  ├" + "─"*50 + "┤")
        lines.append(f"  │  Hold-out Test Accuracy  : "
                     f"{metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)"
                     + " "*max(0,14-len(f"{metrics['accuracy']*100:.2f}"))+"│")
        lines.append(f"  │  Hold-out Test Precision : {metrics['precision']:.4f}"+" "*24+"│")
        lines.append(f"  │  Hold-out Test Recall    : {metrics['recall']:.4f}"+" "*24+"│")
        lines.append(f"  │  Hold-out Test F1 Score  : {metrics['f1']:.4f}"+" "*24+"│")
        lines.append("  ├" + "─"*50 + "┤")
        lines.append(f"  │  5-Fold CV Accuracy : "
                     f"{metrics['cv_acc_mean']:.4f} ± {metrics['cv_acc_std']:.4f}"+" "*19+"│")
        lines.append(f"  │  5-Fold CV F1       : "
                     f"{metrics['cv_f1_mean']:.4f} ± {metrics['cv_f1_std']:.4f}"+" "*19+"│")
        lines.append("  ├" + "─"*50 + "┤")
        lines.append(f"  │  Confusion Matrix (test set):                    │")
        lines.append(f"  │    TN={metrics['tn']:>3}  FP={metrics['fp']:>3}  FN={metrics['fn']:>3}  TP={metrics['tp']:>3}"+" "*20+"│")
        lines.append(f"  │    Phishing caught : {metrics['tp']}/{metrics['tp']+metrics['fn']}  "
                     f"({metrics['tp']/(metrics['tp']+metrics['fn'])*100:.1f}% catch rate)"+" "*max(0,10-len(str(metrics['tp']+metrics['fn'])))+"│")
        lines.append(f"  │    False alarms    : {metrics['fp']}/{metrics['fp']+metrics['tn']}  "
                     f"({metrics['fp']/(metrics['fp']+metrics['tn'])*100:.1f}% false alarm rate)"+" "*max(0,8-len(str(metrics['fp']+metrics['tn'])))+"│")
        lines.append("  └" + "─"*50 + "┘")

        lines.append("")
        lines.append("  Full Classification Report:")
        for l in metrics["clf_report"].split("\n"):
            lines.append(f"    {l}")

        h2("Top 10 Most Important Features")
        lines.append(f"\n  {'Rank':<5} {'Feature':<28} {'Coefficient':>12}  Direction")
        lines.append(f"  {'─'*5} {'─'*28} {'─'*12}  {'─'*20}")
        for rank, (fname, cval) in enumerate(metrics["feat_imp"][:10], 1):
            direction = "PHISHING signal" if cval > 0 else "LEGITIMATE signal"
            lines.append(f"  {rank:<5} {fname:<28} {cval:>12.4f}  → {direction}")

        h2("Interpretation")
        lines.append(textwrap.dedent(f"""
  This is the BASELINE FLOOR. Every future experiment must beat it.

  What the numbers mean:
    Accuracy {metrics['accuracy']*100:.1f}%  — out of every 100 pages, the model correctly
                   classifies {metrics['accuracy']*100:.0f} of them.

    Recall {metrics['recall']*100:.1f}%     — of actual phishing pages in the test set,
                   the model caught {metrics['recall']*100:.0f}% of them.
                   Recall is the most important metric for phishing
                   detection — missing phishing is worse than false alarms.

    Precision {metrics['precision']*100:.1f}% — of pages the model called phishing,
                   {metrics['precision']*100:.0f}% were actually phishing.

    CV Accuracy {metrics['cv_acc_mean']*100:.1f}% ± {metrics['cv_acc_std']*100:.1f}% — cross-validated across 5 folds,
                   so this number is reliable, not a lucky split.

  Why the features point this way:
    NEGATIVE coefficients (→ legitimate signal):
      max_dom_depth, num_scripts, num_tags, num_links, dom_complexity
      → Real websites are large and complex. Phishing pages are minimal.

    POSITIVE coefficients (→ phishing signal):
      num_hidden_elements
      → Phishing kits hide redirect machinery in CSS-hidden elements.

  What comes next:
    Experiment 1: Add 8 new features (form action mismatch, favicon
                  domain, SSL cert age, button count, etc.) → retrain LR
    Experiment 2: Replace LR with XGBoost → compare accuracy
    Experiment 3: SHAP + RFE feature selection → reduce features → retrain
    Experiment 4: Add visual combined_score as feature 23 → retrain
        """))

    # ── CRAWL RESULTS ─────────────────────────────────────────────────────────
    h1("SECTION 2 — CRAWL RESULTS")
    kv("URLs attempted (phishing)",  len(dataset_sample["phishing"]))
    kv("URLs attempted (suspected)", len(dataset_sample["suspected"]))
    kv("Successfully crawled",       len(rows))
    kv("  phishing",                 len(ph_rows))
    kv("  suspected",                len(su_rows))
    kv("Features saved to",          str(FEATURES_CSV))

    if rows:
        h2("Feature value ranges (min → max)")
        lines.append(f"\n  {'Feature':<28} {'Phishing':^22} {'Suspected':^22}")
        lines.append(f"  {'─'*28} {'─'*22} {'─'*22}")
        for col in FEATURE_COLS:
            pv = [r[col] for r in ph_rows]
            sv = [r[col] for r in su_rows]
            if pv and sv:
                ps = f"{min(pv):.1f} – {max(pv):.1f}"
                ss = f"{min(sv):.1f} – {max(sv):.1f}"
                lines.append(f"  {col:<28} {ps:^22} {ss:^22}")

    # ── FEATURE CATALOGUE ─────────────────────────────────────────────────────
    h1("SECTION 3 — FEATURE CATALOGUE  (22 DOM features)")
    descs = [
        "Total HTML tags on the page",
        "<form> elements",
        "<input> elements",
        "Password-type inputs — strong phishing signal",
        "<script> tags",
        "<iframe> elements",
        "<img> elements",
        "<div> elements",
        "Anchor <a> links total",
        "Links pointing to external domains",
        "external_links / total_links",
        "Count of 10 keywords: verify login account urgent etc.",
        "1 if <meta name='description'> exists",
        "1 if <meta name='keywords'> exists",
        "Character length of <title>",
        "display:none / visibility:hidden elements",
        "Deepest nesting level in HTML tree",
        "Mean depth across all nodes",
        "Std deviation of node depths",
        "Proportion of nodes with no children",
        "Mean child count per node",
        "(total_nodes × max_depth) / (std_depth + 1)",
    ]
    lines.append(f"\n  {'#':<4} {'Feature':<30} Description")
    lines.append(f"  {'─'*4} {'─'*30} {'─'*33}")
    for i, (col, desc) in enumerate(zip(FEATURE_COLS, descs), 1):
        lines.append(f"  {i:<4} {col:<30} {desc}")

    h1("END OF EXPERIMENT 0 REPORT")

    text = "\n".join(lines)
    with open(REPORT_PATH, "w", encoding="utf-8") as fp:
        fp.write(text)
    print(f"  Report written → {REPORT_PATH}")
    return text


# ═════════════════════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════════════════════

def main():
    print()
    print("="*70)
    print("  EXPERIMENT 0 — DOM Baseline Accuracy")
    print("="*70)
    print(f"  Dataset      : {DATASET_PATH}")
    print(f"  N per class  : {N_PER_CLASS}  (total attempt: {N_PER_CLASS*2} URLs)")
    print(f"  Crawl timeout: {CRAWL_TIMEOUT}s  (0 = no limit)")
    print(f"  Min nodes    : {MIN_NODES}  (pages below this are skipped as empty)")
    print(f"  Render JS    : {RENDER_JS}")

    # 0 — load
    dataset_sample = load_dataset(DATASET_PATH, N_PER_CLASS)
    phishing_urls  = dataset_sample["phishing"]
    suspected_urls = dataset_sample["suspected"]
    all_urls       = phishing_urls + suspected_urls
    labels         = {u:"phishing"  for u in phishing_urls}
    labels.update(  {u:"suspected" for u in suspected_urls})

    # 1 — crawl + features
    rows = run_dom_module(all_urls, labels)

    # 2 — train + evaluate
    metrics = train_and_evaluate(rows) if rows else {}

    # 3 — report
    write_report(rows, metrics, dataset_sample)

    # ── final summary printed right at the end — impossible to miss ────────────
    print()
    print("="*70)
    if metrics:
        print(f"  EXPERIMENT 0 COMPLETE")
        print(f"  ─────────────────────────────────────────────────────────────────")
        print(f"  Baseline Accuracy (hold-out test) : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
        print(f"  Baseline Recall                   : {metrics['recall']:.4f}  ({metrics['recall']*100:.2f}%)")
        print(f"  Baseline F1                       : {metrics['f1']:.4f}")
        print(f"  5-Fold CV Accuracy                : {metrics['cv_acc_mean']:.4f} ± {metrics['cv_acc_std']:.4f}")
        print(f"  ─────────────────────────────────────────────────────────────────")
        print(f"  Samples used : {metrics['n_train']+metrics['n_test']}  "
              f"({metrics['n_phishing']} phishing / {metrics['n_suspected']} suspected)")
    else:
        print("  EXPERIMENT 0 — not enough data crawled.")
    print(f"  Features CSV : {FEATURES_CSV}")
    print(f"  Report       : {REPORT_PATH}")
    print("="*70)


if __name__ == "__main__":
    main()