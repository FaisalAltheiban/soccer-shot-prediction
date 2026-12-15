"""Train baseline models that predict whether a possession will end in a shot.

Usage (run after build_possessions.py and make_splits.py):
    python scripts/train_baseline.py

Reads:
    data/processed/{train,validation,test}/possessions.csv

Writes:
    results/metrics.json                        all metrics (validation for every model, test for the chosen one)
    figures/shot_rate_by_play_pattern.png        EDA: how the possession started vs. shot rate
    figures/shot_rate_by_start_location.png      EDA: pitch heatmap of shot rate by start location
    figures/pr_curve_validation.png              precision-recall curves on validation
    figures/roc_curve_validation.png             ROC curves on validation
    figures/confusion_matrix_test.png            confusion matrix of the chosen model on test
    figures/feature_importance.png               logistic regression coefficients + random forest importances

Models:
    - Majority-class baseline (always predicts "no shot") — the number to beat
    - Logistic regression (class_weight="balanced")
    - Random forest (class_weight="balanced")

Features are only things known when the possession STARTS (where, how, when).
We deliberately do NOT use n_events / n_passes / n_carries / duration_s, because those
are counted over the whole possession including the shot and would leak the label.

Protocol: models are compared on VALIDATION (PR-AUC). The decision threshold is chosen on
validation to maximize F1. Only the chosen model is evaluated once on TEST.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
LABEL = "label_shot"
PITCH_LENGTH, PITCH_WIDTH = 120, 80   # StatsBomb coordinates; attacking goal is at x=120, y=40
NUMERIC_FEATURES = ["start_x", "start_y", "dist_to_goal", "angle_to_goal", "start_minute", "period"]
CATEGORICAL_FEATURES = ["play_pattern"]


# ---------------------------------------------------------------- data

def load_split(processed_dir, split):
    path = Path(processed_dir) / split / "possessions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run build_possessions.py and make_splits.py first.")
    return pd.read_csv(path)


def add_features(df):
    """Geometry features from the start location (goal centre = (120, 40))."""
    df = df.dropna(subset=["start_x", "start_y"]).copy()
    dx = PITCH_LENGTH - df["start_x"]
    dy = (df["start_y"] - PITCH_WIDTH / 2).abs()
    df["dist_to_goal"] = np.hypot(dx, dy)
    df["angle_to_goal"] = np.degrees(np.arctan2(dy, dx))   # 0 = straight in front of goal
    return df


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def make_models():
    return {
        "majority_baseline": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", DummyClassifier(strategy="most_frequent")),
        ]),
        "logistic_regression": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]),
        "random_forest": Pipeline([
            ("prep", make_preprocessor()),
            ("clf", RandomForestClassifier(
                n_estimators=300, min_samples_leaf=20, class_weight="balanced",
                random_state=SEED, n_jobs=-1,
            )),
        ]),
    }


# ---------------------------------------------------------------- evaluation

def best_f1_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.argmax(f1[:-1])) if len(thresholds) else 0
    return float(thresholds[best]) if len(thresholds) else 0.5


def score(y_true, scores, threshold):
    y_pred = (scores >= threshold).astype(int)
    has_both = len(np.unique(y_true)) == 2
    return {
        "pr_auc": round(float(average_precision_score(y_true, scores)), 4) if has_both else None,
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4) if has_both else None,
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "threshold": round(float(threshold), 4),
    }


# ---------------------------------------------------------------- figures

def draw_pitch(ax):
    ax.plot([0, 120, 120, 0, 0], [0, 0, 80, 80, 0], color="black", lw=1)
    ax.plot([60, 60], [0, 80], color="black", lw=1)
    for x0, x1 in [(0, 18), (120, 102)]:              # penalty boxes
        ax.plot([x0, x1, x1, x0], [18, 18, 62, 62], color="black", lw=1)
    ax.set_xlim(0, 120); ax.set_ylim(80, 0)           # StatsBomb y runs top to bottom
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])


def plot_play_pattern(train, out):
    rates = train.groupby("play_pattern")[LABEL].agg(["mean", "count"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(rates.index, rates["mean"] * 100, color="#4C72B0")
    for i, (rate, n) in enumerate(zip(rates["mean"], rates["count"])):
        ax.text(rate * 100 + 0.5, i, f"{rate:.0%} (n={n})", va="center", fontsize=8)
    ax.axvline(train[LABEL].mean() * 100, color="gray", ls="--", lw=1, label="overall")
    ax.set_xlabel("Possessions ending in a shot (%)")
    ax.set_title("Shot rate by how the possession started (train)")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_location_heatmap(train, out, bins=(12, 8), min_count=10):
    shots, xe, ye = np.histogram2d(train["start_x"], train["start_y"], bins=bins,
                                   range=[[0, 120], [0, 80]], weights=train[LABEL])
    counts, _, _ = np.histogram2d(train["start_x"], train["start_y"], bins=bins,
                                  range=[[0, 120], [0, 80]])
    rate = np.where(counts >= min_count, shots / np.maximum(counts, 1), np.nan)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    mesh = ax.pcolormesh(xe, ye, rate.T * 100, cmap="Reds", vmin=0)
    draw_pitch(ax)
    fig.colorbar(mesh, ax=ax, label="Shot rate (%)", shrink=0.8)
    ax.set_title(f"Shot rate by possession start location (train, attacking left→right)\n"
                 f"blank = fewer than {min_count} possessions")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_pr_curves(y_val, val_scores, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in val_scores.items():
        if name == "majority_baseline":
            continue
        p, r, _ = precision_recall_curve(y_val, s)
        ax.plot(r, p, label=f"{name} (PR-AUC={average_precision_score(y_val, s):.3f})")
    ax.axhline(y_val.mean(), color="gray", ls="--", lw=1, label=f"chance ({y_val.mean():.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)
    ax.set_title("Precision-recall on validation")
    ax.legend()
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_roc_curves(y_val, val_scores, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, s in val_scores.items():
        if name == "majority_baseline":
            continue
        fpr, tpr, _ = roc_curve(y_val, s)
        ax.plot(fpr, tpr, label=f"{name} (ROC-AUC={roc_auc_score(y_val, s):.3f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="chance (0.500)")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("ROC on validation")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_confusion(y_test, y_pred, name, out):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["no shot", "shot"], cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"{name} on test")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


def plot_feature_importance(models, out):
    lr, rf = models["logistic_regression"], models["random_forest"]
    names = [n.split("__", 1)[1].replace("play_pattern_", "pattern: ")
             for n in lr.named_steps["prep"].get_feature_names_out()]
    coefs = lr.named_steps["clf"].coef_[0]
    importances = rf.named_steps["clf"].feature_importances_

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = np.argsort(coefs)
    axes[0].barh(np.array(names)[order], coefs[order],
                 color=["#C44E52" if c < 0 else "#55A868" for c in coefs[order]])
    axes[0].axvline(0, color="black", lw=0.8)
    axes[0].set_title("Logistic regression coefficients\n(standardized; + = more likely to shoot)")
    order = np.argsort(importances)
    axes[1].barh(np.array(names)[order], importances[order], color="#4C72B0")
    axes[1].set_title("Random forest feature importance")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--figures-dir", default="figures")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    figures, results = Path(args.figures_dir), Path(args.results_dir)
    figures.mkdir(parents=True, exist_ok=True); results.mkdir(parents=True, exist_ok=True)

    train, val, test = (add_features(load_split(args.processed_dir, s))
                        for s in ("train", "validation", "test"))
    features = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X_train, y_train = train[features], train[LABEL].to_numpy()
    X_val, y_val = val[features], val[LABEL].to_numpy()
    X_test, y_test = test[features], test[LABEL].to_numpy()

    print(f"train {len(train)}  validation {len(val)}  test {len(test)} possessions")
    print(f"shot rate  train {y_train.mean():.1%}  validation {y_val.mean():.1%}  test {y_test.mean():.1%}\n")

    plot_play_pattern(train, figures / "shot_rate_by_play_pattern.png")
    plot_location_heatmap(train, figures / "shot_rate_by_start_location.png")

    models = make_models()
    val_scores, val_metrics, thresholds = {}, {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        s = model.predict_proba(X_val)[:, 1]
        thresholds[name] = 0.5 if name == "majority_baseline" else best_f1_threshold(y_val, s)
        val_scores[name] = s
        val_metrics[name] = score(y_val, s, thresholds[name])

    print("VALIDATION")
    print(f"{'model':<22}{'PR-AUC':>8}{'ROC-AUC':>9}{'F1':>7}{'prec':>7}{'recall':>8}{'acc':>7}")
    for name, m in val_metrics.items():
        fmt = lambda v: f"{v:.3f}" if v is not None else "  -  "
        print(f"{name:<22}{fmt(m['pr_auc']):>8}{fmt(m['roc_auc']):>9}{m['f1']:>7.3f}"
              f"{m['precision']:>7.3f}{m['recall']:>8.3f}{m['accuracy']:>7.3f}")

    candidates = {n: m for n, m in val_metrics.items() if n != "majority_baseline"}
    chosen = max(candidates, key=lambda n: candidates[n]["pr_auc"] or 0)
    test_scores = models[chosen].predict_proba(X_test)[:, 1]
    test_metrics = score(y_test, test_scores, thresholds[chosen])
    baseline_test = score(y_test, models["majority_baseline"].predict_proba(X_test)[:, 1], 0.5)

    print(f"\nTEST (chosen by validation PR-AUC: {chosen}, threshold {thresholds[chosen]:.3f})")
    for k in ("pr_auc", "roc_auc", "f1", "precision", "recall", "accuracy"):
        print(f"  {k:<10}{test_metrics[k]:.3f}")
    print(f"  (majority baseline on test: accuracy {baseline_test['accuracy']:.3f}, F1 0.000)")

    plot_pr_curves(y_val, val_scores, figures / "pr_curve_validation.png")
    plot_roc_curves(y_val, val_scores, figures / "roc_curve_validation.png")
    plot_confusion(y_test, (test_scores >= thresholds[chosen]).astype(int), chosen,
                   figures / "confusion_matrix_test.png")
    plot_feature_importance(models, figures / "feature_importance.png")

    with open(results / "metrics.json", "w") as f:
        json.dump({
            "features": features,
            "n_possessions": {"train": len(train), "validation": len(val), "test": len(test)},
            "shot_rate": {"train": round(float(y_train.mean()), 4),
                          "validation": round(float(y_val.mean()), 4),
                          "test": round(float(y_test.mean()), 4)},
            "validation": val_metrics,
            "chosen_model": chosen,
            "test": {chosen: test_metrics, "majority_baseline": baseline_test},
        }, f, indent=2)

    print(f"\nSaved figures to {figures}/ and metrics to {results / 'metrics.json'}")


if __name__ == "__main__":
    main()