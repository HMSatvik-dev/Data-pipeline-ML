"""Matplotlib / seaborn plot helpers for evaluation evidence (non-interactive Agg backend)."""

from __future__ import annotations

import os

# Headless / script-safe plotting
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

sns.set_theme(style="whitegrid", context="notebook")


def savefig(path: Path, *, dpi: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_confusion_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[int],
    out_path: Path,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    cm = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, ax=ax, colorbar=True, normalize=None
    )
    ax.set_title(title)
    savefig(out_path)


def plot_roc_binary(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, name="model")
    ax.plot([0, 1], [0, 1], "k--", label="chance", linewidth=1)
    ax.set_title(title)
    ax.legend(loc="lower right")
    savefig(out_path)


def plot_pr_binary(y_true: np.ndarray, y_score: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax, name="model")
    ax.set_title(title)
    savefig(out_path)


def plot_roc_multiclass_ovr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_labels: list[int],
    out_path: Path,
    title: str,
) -> None:
    """One-vs-rest ROC curves (macro-style visualization)."""
    from sklearn.preprocessing import label_binarize

    y = np.asarray(y_true).astype(int).ravel()
    classes = np.array(class_labels)
    Y = label_binarize(y, classes=classes)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(classes):
        if Y.shape[1] <= i:
            break
        RocCurveDisplay.from_predictions(
            Y[:, i], y_prob[:, i], ax=ax, name=f"class {c}", plot_chance_level=(i == 0)
        )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="chance")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    savefig(out_path)


def plot_pr_multiclass_ovr(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_labels: list[int],
    out_path: Path,
    title: str,
) -> None:
    from sklearn.preprocessing import label_binarize

    y = np.asarray(y_true).astype(int).ravel()
    classes = np.array(class_labels)
    Y = label_binarize(y, classes=classes)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, c in enumerate(classes):
        if Y.shape[1] <= i:
            break
        PrecisionRecallDisplay.from_predictions(Y[:, i], y_prob[:, i], ax=ax, name=f"class {c}")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    savefig(out_path)


def plot_calibration_binary(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_path: Path,
    title: str,
    n_bins: int = 10,
) -> None:
    prob_true, prob_pred = calibration_curve(
        np.asarray(y_true).ravel(), np.asarray(y_prob).ravel(), n_bins=n_bins, strategy="uniform"
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, marker="o", label="model")
    ax.plot([0, 1], [0, 1], "k--", label="perfect")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.legend()
    savefig(out_path)


def plot_learning_curve(
    train_sizes: np.ndarray,
    train_scores: np.ndarray,
    val_scores: np.ndarray,
    out_path: Path,
    title: str,
) -> None:
    train_m = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_m = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(train_sizes, train_m, "o-", label="train (CV fold mean)")
    ax.fill_between(train_sizes, train_m - train_std, train_m + train_std, alpha=0.2)
    ax.plot(train_sizes, val_m, "o-", label="validation (CV)")
    ax.fill_between(train_sizes, val_m - val_std, val_m + val_std, alpha=0.2)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend()
    savefig(out_path)


def plot_feature_importance_bar(
    names: list[str],
    values: np.ndarray,
    out_path: Path,
    title: str,
    top_k: int = 20,
) -> None:
    order = np.argsort(np.abs(values))[-top_k:]
    fig, ax = plt.subplots(figsize=(8, max(4, top_k * 0.22)))
    y_pos = np.arange(len(order))
    ax.barh(y_pos, values[order])
    ax.set_yticks(y_pos)
    ax.set_yticklabels([names[i] for i in order], fontsize=8)
    ax.set_title(title)
    ax.invert_yaxis()
    savefig(out_path)


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> None:
    res = np.asarray(y_true).ravel() - np.asarray(y_pred).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(np.asarray(y_pred).ravel(), res, alpha=0.15, s=8)
    axes[0].axhline(0.0, color="k", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Residual (y - ŷ)")
    axes[0].set_title("Residuals vs predicted")
    axes[1].hist(res, bins=40, edgecolor="black", alpha=0.75)
    axes[1].set_title("Residual distribution")
    fig.suptitle(title)
    savefig(out_path)


def plot_prediction_distribution(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(np.asarray(y_true).ravel(), bins=40, alpha=0.5, label="actual", density=True)
    ax.hist(np.asarray(y_pred).ravel(), bins=40, alpha=0.5, label="predicted", density=True)
    ax.legend()
    ax.set_title(title)
    savefig(out_path)


def plot_shap_summary(
    model: Any,
    X_sample: np.ndarray,
    feature_names: list[str],
    out_path: Path,
    max_samples: int = 500,
) -> bool:
    """Returns True if SHAP plot was written (tree models use TreeExplainer)."""
    try:
        import shap  # type: ignore[import-untyped]
    except ImportError:
        return False
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    tree_types = (
        RandomForestClassifier,
        RandomForestRegressor,
        GradientBoostingClassifier,
        GradientBoostingRegressor,
        ExtraTreesClassifier,
        DecisionTreeClassifier,
        DecisionTreeRegressor,
    )
    if not isinstance(model, tree_types):
        return False
    rng = np.random.RandomState(42)
    n = min(max_samples, len(X_sample))
    idx = rng.choice(len(X_sample), size=n, replace=False)
    Xs = X_sample[idx]
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(Xs)
    fig = plt.figure(figsize=(9, 5))
    if isinstance(sv, list):
        shap.summary_plot(sv[0], Xs, feature_names=feature_names, show=False)
    else:
        shap.summary_plot(sv, Xs, feature_names=feature_names, show=False)
    savefig(out_path)
    return True
