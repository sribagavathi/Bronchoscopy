"""Model evaluation, medical metrics, and diagnostic visualization plots."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Sequence

_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "matplotlib"
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from torch import nn
from torch.utils.data import DataLoader

from src.data import build_transforms
from src.gradcam import GradCAM, overlay_gradcam


@torch.no_grad()
def predict_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run inference over a DataLoader and return (y_true, y_pred, y_prob)."""
    model.eval()
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_targets.append(labels.numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.argmax(y_prob, axis=1)
    return y_true, y_pred, y_prob


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute multi-class classification metrics including Macro F1 and OvR ROC-AUC."""
    num_classes = len(class_names)
    labels_idx = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    roc_auc_ovr: float | None = None
    per_class_auc: dict[str, float] = {}
    present_classes = np.unique(y_true)
    if len(present_classes) == num_classes:
        roc_auc_ovr = float(
            roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro", labels=labels_idx)
        )
        y_bin = label_binarize(y_true, classes=labels_idx)
        for idx, name in enumerate(class_names):
            per_class_auc[name] = float(roc_auc_score(y_bin[:, idx], y_prob[:, idx]))

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels_idx,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "roc_auc_ovr_macro": roc_auc_ovr,
        "per_class_roc_auc": per_class_auc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
) -> None:
    """Save a dual-annotated confusion matrix (raw counts and row-normalized recall)."""
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), np.maximum(row_sums, 1.0))

    annotations = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annotations[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm_norm,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        vmin=0.0,
        vmax=1.0,
        cbar_kws={"label": "Row Recall"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("Test Set Confusion Matrix (Counts & Recall %)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
) -> None:
    """Plot One-vs-Rest ROC curves for each diagnostic class."""
    num_classes = len(class_names)
    if len(np.unique(y_true)) < 2:
        return

    y_bin = label_binarize(y_true, classes=list(range(num_classes)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))

    for idx, name in enumerate(class_names):
        if y_bin[:, idx].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, idx], y_prob[:, idx])
        auc_val = roc_auc_score(y_bin[:, idx], y_prob[:, idx])
        ax.plot(fpr, tpr, linewidth=2.0, label=f"{name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.6, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("One-vs-Rest ROC Curves (Test Set)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_training_curves(history_df: pd.DataFrame, save_path: Path) -> None:
    """Plot training/validation loss, accuracy, and macro-F1 across epochs."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    epochs = history_df["epoch"]

    axes[0].plot(epochs, history_df["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history_df["val_loss"], label="Val Loss", marker="o", markersize=3)
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history_df["train_acc"], label="Train Acc", marker="o", markersize=3)
    axes[1].plot(epochs, history_df["val_acc"], label="Val Acc", marker="o", markersize=3)
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, history_df["train_macro_f1"], label="Train Macro F1", marker="o", markersize=3)
    axes[2].plot(epochs, history_df["val_macro_f1"], label="Val Macro F1", marker="o", markersize=3)
    axes[2].set_title("Macro F1-Score")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def save_gradcam_sample_grid(
    model: nn.Module,
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
    image_size: int,
    device: torch.device,
    save_path: Path,
    samples_per_class: int = 2,
) -> None:
    """Generate a visual grid of test images and their Grad-CAM overlays."""
    _, eval_tf = build_transforms(image_size=image_size)
    chosen_indices: list[int] = []
    for cls_idx in range(len(class_names)):
        cls_rows = np.where(test_df["label"].to_numpy() == cls_idx)[0]
        if len(cls_rows) > 0:
            chosen_indices.extend(cls_rows[:samples_per_class].tolist())

    if not chosen_indices:
        return

    gradcam = GradCAM(model)
    n_rows = len(chosen_indices)
    fig, axes = plt.subplots(n_rows, 2, figsize=(7.5, 3.0 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    try:
        for row_idx, df_idx in enumerate(chosen_indices):
            row = test_df.iloc[df_idx]
            with Image.open(row["filepath"]) as img:
                orig = img.convert("RGB")

            inp = eval_tf(orig).unsqueeze(0).to(device)
            cam, pred_idx, _ = gradcam.generate(inp)
            overlay = overlay_gradcam(orig, cam)

            true_name = class_names[int(row["label"])]
            pred_name = class_names[int(pred_idx)]
            conf = float(y_prob[df_idx, int(y_pred[df_idx])])

            axes[row_idx, 0].imshow(orig)
            axes[row_idx, 0].set_title(f"Original | True: {true_name} (ID {row['patient_id']})", fontsize=9)
            axes[row_idx, 0].axis("off")

            axes[row_idx, 1].imshow(overlay)
            axes[row_idx, 1].set_title(f"Grad-CAM | Pred: {pred_name} ({conf:.1%})", fontsize=9)
            axes[row_idx, 1].axis("off")
    finally:
        gradcam.close()

    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def evaluate_and_save(
    model: nn.Module,
    loader: DataLoader,
    test_df: pd.DataFrame,
    class_names: Sequence[str],
    image_size: int,
    device: torch.device,
    output_dir: Path,
) -> dict[str, Any]:
    """Run full test-set evaluation and save metrics JSON + diagnostic plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_pred, y_prob = predict_loader(model, loader, device)
    metrics = compute_metrics(y_true, y_pred, y_prob, class_names)

    metrics_path = output_dir / "test_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = np.asarray(metrics["confusion_matrix"], dtype=int)
    plot_confusion_matrix(cm, class_names, output_dir / "confusion_matrix.png")
    plot_roc_curves(y_true, y_prob, class_names, output_dir / "roc_curves.png")
    save_gradcam_sample_grid(
        model=model,
        test_df=test_df.reset_index(drop=True),
        y_pred=y_pred,
        y_prob=y_prob,
        class_names=class_names,
        image_size=image_size,
        device=device,
        save_path=output_dir / "sample_gradcam_grid.png",
    )

    preds_df = test_df.reset_index(drop=True).copy()
    preds_df["pred_label"] = y_pred
    preds_df["pred_class"] = [class_names[i] for i in y_pred]
    for idx, name in enumerate(class_names):
        preds_df[f"prob_{name.lower()}"] = y_prob[:, idx]
    preds_df.to_csv(output_dir / "test_predictions.csv", index=False)

    return metrics
