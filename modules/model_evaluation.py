"""Model evaluation, temperature calibration, and training/evaluation report generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from utils.helpers import save_json, utc_timestamp_iso

logger = logging.getLogger("emotion_detection.evaluation")


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) on multi-class predictions."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def fit_temperature_scaling(val_probs: np.ndarray, y_val: np.ndarray) -> Tuple[float, float, float]:
    """Fit post-hoc temperature scaling on held-out validation probabilities.

    Returns `(optimal_temperature, ece_before, ece_after)`.
    """
    if len(y_val) == 0:
        return 1.0, 0.0, 0.0

    eps = 1e-7
    log_probs = np.log(np.clip(val_probs, eps, 1.0))
    ece_before = compute_ece(val_probs, y_val)

    def nll_for_temp(t: float) -> float:
        scaled = log_probs / t
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        probs_t = exp_s / np.sum(exp_s, axis=1, keepdims=True)
        chosen = np.clip(probs_t[np.arange(len(y_val)), y_val], eps, 1.0)
        return float(-np.mean(np.log(chosen)))

    res = minimize_scalar(nll_for_temp, bounds=(0.2, 5.0), method="bounded")
    opt_t = float(res.x) if res.success else 1.0

    scaled = log_probs / opt_t
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    cal_probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    ece_after = compute_ece(cal_probs, y_val)
    return opt_t, ece_before, ece_after


def plot_training_history(
    history_dict: Dict[str, List[float]],
    output_path: Path = config.TRAINING_GRAPHS_DIR / "accuracy_loss_curves.png",
) -> Path:
    """Save accuracy and loss training curves as a dark-styled PNG figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = list(range(1, len(history_dict.get("loss", [])) + 1))

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    fig.patch.set_facecolor("#0b1120")

    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, linestyle="--", alpha=0.25, color="#38bdf8")

    # Accuracy curve
    acc_key = "accuracy" if "accuracy" in history_dict else "acc"
    val_acc_key = "val_accuracy" if "val_accuracy" in history_dict else "val_acc"
    if acc_key in history_dict:
        axes[0].plot(epochs, history_dict[acc_key], label="Train Accuracy", color="#22d3ee", lw=2.2)
    if val_acc_key in history_dict:
        axes[0].plot(
            epochs, history_dict[val_acc_key], label="Val Accuracy", color="#22c55e", lw=2.2
        )
    axes[0].set_title("Model Accuracy", fontsize=13, fontweight="bold", color="#f8fafc")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False)

    # Loss curve
    if "loss" in history_dict:
        axes[1].plot(epochs, history_dict["loss"], label="Train Loss", color="#f97316", lw=2.2)
    if "val_loss" in history_dict:
        axes[1].plot(
            epochs, history_dict["val_loss"], label="Val Loss", color="#ef4444", lw=2.2
        )
    axes[1].set_title("Model Loss (Categorical Cross-Entropy)", fontsize=13, fontweight="bold", color="#f8fafc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend(frameon=False)

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path = config.TRAINING_GRAPHS_DIR / "confusion_matrix.png",
) -> Path:
    """Save an annotated confusion matrix heatmap PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(8.5, 7), dpi=150)
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#111827")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#1e293b",
    )
    ax.set_title("Confusion Matrix (Test Set)", fontsize=14, fontweight="bold", color="#f8fafc", pad=14)
    ax.set_xlabel("Predicted Expression", fontsize=11, color="#cbd5e1")
    ax.set_ylabel("True Expression", fontsize=11, color="#cbd5e1")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_model_outputs(
    y_true: np.ndarray,
    test_probs: np.ndarray,
    class_names: List[str],
    history_dict: Optional[Dict[str, List[float]]] = None,
    val_probs: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    test_loss: Optional[float] = None,
    dataset_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute real evaluation metrics, fit temperature calibration, and persist reports."""
    y_pred = np.argmax(test_probs, axis=1)
    labels_idx = list(range(len(class_names)))

    test_acc = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    # Fit temperature scaling on held-out validation predictions if supplied
    opt_temp, val_ece_before, val_ece_after = 1.0, 0.0, 0.0
    if val_probs is not None and y_val is not None and len(y_val) > 0:
        opt_temp, val_ece_before, val_ece_after = fit_temperature_scaling(val_probs, y_val)

    test_ece_raw = compute_ece(test_probs, y_true)
    eps = 1e-7
    scaled = np.log(np.clip(test_probs, eps, 1.0)) / opt_temp
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    cal_test_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    test_ece_cal = compute_ece(cal_test_probs, y_true)

    cm_path = plot_confusion_matrix(cm, class_names)
    curves_path = plot_training_history(history_dict) if history_dict else None

    per_class_rows = []
    for cname in class_names:
        metrics = report_dict.get(cname, {})
        per_class_rows.append(
            {
                "class": cname,
                "precision": round(float(metrics.get("precision", 0.0)), 4),
                "recall": round(float(metrics.get("recall", 0.0)), 4),
                "f1_score": round(float(metrics.get("f1-score", 0.0)), 4),
                "support": int(metrics.get("support", 0)),
            }
        )

    pd.DataFrame(per_class_rows).to_csv(
        config.REPORTS_DIR / "classification_report.csv", index=False
    )

    final_train_acc = None
    final_val_acc = None
    final_train_loss = None
    final_val_loss = None
    best_val_acc = None
    epochs_trained = 0
    if history_dict:
        acc_list = history_dict.get("accuracy", [])
        val_acc_list = history_dict.get("val_accuracy", [])
        loss_list = history_dict.get("loss", [])
        val_loss_list = history_dict.get("val_loss", [])
        epochs_trained = len(loss_list)
        if acc_list:
            final_train_acc = float(acc_list[-1])
        if val_acc_list:
            final_val_acc = float(val_acc_list[-1])
            best_val_acc = float(max(val_acc_list))
        if loss_list:
            final_train_loss = float(loss_list[-1])
        if val_loss_list:
            final_val_loss = float(val_loss_list[-1])

    evaluation_payload: Dict[str, Any] = {
        "evaluated_at": utc_timestamp_iso(),
        "model_path": str(config.KERAS_MODEL_PATH),
        "class_names": class_names,
        "epochs_trained": epochs_trained,
        "train_accuracy": final_train_acc,
        "val_accuracy": final_val_acc,
        "best_val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "train_loss": final_train_loss,
        "val_loss": final_val_loss,
        "test_loss": float(test_loss) if test_loss is not None else None,
        "macro_precision": float(precision_macro),
        "macro_recall": float(recall_macro),
        "macro_f1": float(f1_macro),
        "weighted_precision": float(precision_weighted),
        "weighted_recall": float(recall_weighted),
        "weighted_f1": float(f1_weighted),
        "calibration_temperature": opt_temp,
        "val_ece_before_calibration": val_ece_before,
        "val_ece_after_calibration": val_ece_after,
        "test_ece_raw": test_ece_raw,
        "test_ece_calibrated": test_ece_cal,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": per_class_rows,
        "dataset_summary": dataset_summary or {},
        "artifacts": {
            "confusion_matrix_png": str(cm_path),
            "training_curves_png": str(curves_path) if curves_path else None,
        },
    }

    save_json(config.EVALUATION_REPORT_PATH, evaluation_payload)
    return evaluation_payload
