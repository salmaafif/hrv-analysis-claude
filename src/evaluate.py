"""Evaluation metrics, confusion matrix, SHAP analysis, and result reports."""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    cohen_kappa_score,
    confusion_matrix,
)
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 3,
) -> Dict[str, float]:
    """Compute accuracy, macro-F1, AUC-ROC (OvR), and Cohen's kappa.

    Parameters
    ----------
    y_prob : (N, C) probability array; if None, AUC is skipped.
    """
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "kappa":    float(cohen_kappa_score(y_true, y_pred)),
    }

    if y_prob is not None:
        try:
            present = np.unique(y_true)
            if len(present) == num_classes:
                metrics["auc_roc"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
            else:
                metrics["auc_roc"] = float("nan")
        except Exception:
            metrics["auc_roc"] = float("nan")

    return metrics


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    save_path: str,
    title: str = "Confusion Matrix",
) -> None:
    """Save a normalised confusion-matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f",
        xticklabels=class_names, yticklabels=class_names,
        cmap="Blues", ax=ax, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def shap_analysis(
    model,
    X: np.ndarray,
    feature_names: List[str],
    save_path: str,
    max_display: int = 15,
) -> None:
    """Run SHAP analysis and save a summary bar plot.

    Works with sklearn-compatible estimators or feature-mode models
    wrapped with a predict_proba interface.
    """
    import shap

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    try:
        # Try TreeExplainer (sklearn models)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X)
    except Exception:
        # Fall back to KernelExplainer (model-agnostic)
        background = shap.sample(X, min(50, len(X)))

        def predict_fn(x):
            import torch
            t = torch.tensor(x, dtype=torch.float32)
            with torch.no_grad():
                out = model(t)
            return torch.softmax(out, dim=1).numpy()

        explainer = shap.KernelExplainer(predict_fn, background)
        shap_values = explainer.shap_values(X[:min(50, len(X))])

    fig, ax = plt.subplots(figsize=(8, 5))
    if isinstance(shap_values, list):
        # Multi-class: average absolute SHAP across classes
        mean_abs = np.mean([np.abs(sv) for sv in shap_values], axis=0)
        feat_importance = mean_abs.mean(axis=0)
        idx_sorted = np.argsort(feat_importance)[::-1][:max_display]
        ax.barh(
            [feature_names[i] for i in idx_sorted[::-1]],
            feat_importance[idx_sorted[::-1]],
        )
    else:
        shap.summary_plot(shap_values, X, feature_names=feature_names,
                          show=False, max_display=max_display)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        return

    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Feature Importance (SHAP)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Aggregate report
# ---------------------------------------------------------------------------

def generate_report(
    all_fold_results: List[Dict],
    save_path: str,
) -> pd.DataFrame:
    """Aggregate per-fold metrics and write a JSON + CSV report.

    Parameters
    ----------
    all_fold_results : list of dicts, each with keys matching compute_metrics output
                       plus 'subject' (str)
    save_path : base path without extension; saves .json and .csv
    """
    df = pd.DataFrame(all_fold_results)
    numeric_cols = df.select_dtypes(include="number").columns
    summary = df[numeric_cols].agg(["mean", "std"])

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    df.to_csv(save_path + "_per_fold.csv", index=False)
    summary.to_csv(save_path + "_summary.csv")

    report = {
        "per_fold": df.to_dict(orient="records"),
        "summary":  summary.to_dict(),
    }
    with open(save_path + ".json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    return df
