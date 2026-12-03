"""Two-stage transfer learning trainer for BI2K-3 bronchoscopic classification."""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.config import load_config
from src.data import (
    build_dataloaders,
    compute_class_weights,
    create_patient_grouped_splits,
    scan_dataset,
    verify_no_patient_leakage,
)
from src.evaluate import evaluate_and_save, plot_training_curves
from src.model import (
    build_cnn_model,
    count_parameters,
    set_backbone_trainable,
    split_backbone_and_head_params,
)


def set_seed(seed: int) -> None:
    """Make training deterministic across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    desc: str = "",
) -> dict[str, float]:
    """Run one training or evaluation epoch and return loss, accuracy, and macro_f1."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    pbar = tqdm(loader, desc=desc, leave=False)
    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
        all_preds.append(preds)
        all_targets.append(labels.detach().cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    return {
        "loss": total_loss / max(total_samples, 1),
        "acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def prepare_splits(cfg: dict[str, Any], force_resplit: bool = False) -> pd.DataFrame:
    """Create or load patient-disjoint train/val/test splits and print summary."""
    data_cfg = cfg["data"]
    splits_path = Path(data_cfg["splits_csv"])
    splits_path.parent.mkdir(parents=True, exist_ok=True)

    if splits_path.exists() and not force_resplit:
        splits_df = pd.read_csv(splits_path)
    else:
        raw_df = scan_dataset(data_cfg["data_dir"], data_cfg["class_names"])
        splits_df = create_patient_grouped_splits(
            raw_df,
            train_ratio=float(data_cfg["train_ratio"]),
            val_ratio=float(data_cfg["val_ratio"]),
            test_ratio=float(data_cfg["test_ratio"]),
            seed=int(data_cfg["seed"]),
        )
        splits_df.to_csv(splits_path, index=False)

    verify_no_patient_leakage(splits_df)
    summary = (
        splits_df.groupby(["split", "class_name"])
        .agg(images=("filepath", "count"), patients=("patient_id", "nunique"))
        .reset_index()
    )
    print("\nDataset split summary (patient-disjoint):")
    print(summary.to_string(index=False))
    return splits_df


def train_pipeline(cfg: dict[str, Any], force_resplit: bool = False) -> dict[str, Any]:
    """Execute full two-stage training, checkpointing, and test evaluation."""
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    out_cfg = cfg["output"]

    set_seed(int(data_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    artifacts_dir = Path(out_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(out_cfg["checkpoint_path"])

    splits_df = prepare_splits(cfg, force_resplit=force_resplit)
    loaders = build_dataloaders(
        splits_df,
        image_size=int(data_cfg["image_size"]),
        batch_size=int(train_cfg["batch_size"]),
        num_workers=int(data_cfg["num_workers"]),
    )

    train_labels = splits_df.loc[splits_df["split"] == "train", "label"].to_numpy()
    class_weights = None
    if bool(train_cfg["use_class_weights"]):
        class_weights = compute_class_weights(train_labels, int(model_cfg["num_classes"])).to(device)
        print(f"Class weights: {np.round(class_weights.cpu().numpy(), 3).tolist()}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(train_cfg["label_smoothing"]),
    )

    model = build_cnn_model(
        backbone=str(model_cfg["backbone"]),
        num_classes=int(model_cfg["num_classes"]),
        pretrained=bool(model_cfg["pretrained"]),
        dropout=float(model_cfg["dropout"]),
    ).to(device)

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_epoch = 0
    epochs_without_improve = 0
    total_epochs = 0

    def maybe_save_best(epoch_num: int, val_metrics: dict[str, float]) -> bool:
        nonlocal best_val_f1, best_val_acc, best_epoch
        improved = (val_metrics["macro_f1"] > best_val_f1) or (
            np.isclose(val_metrics["macro_f1"], best_val_f1) and val_metrics["acc"] > best_val_acc
        )
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_acc = val_metrics["acc"]
            best_epoch = epoch_num
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone": str(model_cfg["backbone"]),
                    "num_classes": int(model_cfg["num_classes"]),
                    "class_names": list(data_cfg["class_names"]),
                    "image_size": int(data_cfg["image_size"]),
                    "dropout": float(model_cfg["dropout"]),
                    "best_val_macro_f1": best_val_f1,
                    "best_val_acc": best_val_acc,
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )
            return True
        return False

    # Stage 1: Classifier head warmup (backbone frozen)
    warmup_epochs = int(train_cfg["warmup_epochs"])
    if warmup_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        total_p, train_p = count_parameters(model.parameters())
        print(f"\n[Stage 1: Head Warmup] Backbone={model_cfg['backbone']} | Trainable params: {train_p:,}/{total_p:,}")
        _, head_params = split_backbone_and_head_params(model)
        warmup_opt = AdamW(
            head_params,
            lr=float(train_cfg["warmup_lr"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )
        for ep in range(1, warmup_epochs + 1):
            total_epochs += 1
            t0 = time.perf_counter()
            tr = run_epoch(model, loaders["train"], criterion, device, warmup_opt, desc=f"Warmup {ep}/{warmup_epochs}")
            va = run_epoch(model, loaders["val"], criterion, device, None, desc="Val")
            dt = time.perf_counter() - t0
            saved = maybe_save_best(total_epochs, va)
            history.append(
                {
                    "epoch": total_epochs,
                    "stage": "warmup",
                    "train_loss": tr["loss"],
                    "train_acc": tr["acc"],
                    "train_macro_f1": tr["macro_f1"],
                    "val_loss": va["loss"],
                    "val_acc": va["acc"],
                    "val_macro_f1": va["macro_f1"],
                    "seconds": dt,
                }
            )
            mark = " *best*" if saved else ""
            print(
                f"Epoch {total_epochs:02d} [warmup] | "
                f"train loss={tr['loss']:.4f} acc={tr['acc']:.3f} f1={tr['macro_f1']:.3f} | "
                f"val loss={va['loss']:.4f} acc={va['acc']:.3f} f1={va['macro_f1']:.3f} ({dt:.1f}s){mark}"
            )

    # Stage 2: Full fine-tuning with differential learning rates
    finetune_epochs = int(train_cfg["finetune_epochs"])
    if finetune_epochs > 0:
        set_backbone_trainable(model, trainable=True)
        total_p, train_p = count_parameters(model.parameters())
        print(f"\n[Stage 2: Fine-Tuning] Trainable params: {train_p:,}/{total_p:,}")
        backbone_params, head_params = split_backbone_and_head_params(model)
        ft_opt = AdamW(
            [
                {"params": backbone_params, "lr": float(train_cfg["backbone_lr"])},
                {"params": head_params, "lr": float(train_cfg["head_lr"])},
            ],
            weight_decay=float(train_cfg["weight_decay"]),
        )
        scheduler = CosineAnnealingLR(ft_opt, T_max=finetune_epochs, eta_min=1e-6)
        patience = int(train_cfg["patience"])

        for ep in range(1, finetune_epochs + 1):
            total_epochs += 1
            t0 = time.perf_counter()
            tr = run_epoch(model, loaders["train"], criterion, device, ft_opt, desc=f"Finetune {ep}/{finetune_epochs}")
            va = run_epoch(model, loaders["val"], criterion, device, None, desc="Val")
            scheduler.step()
            dt = time.perf_counter() - t0

            saved = maybe_save_best(total_epochs, va)
            if saved:
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1

            history.append(
                {
                    "epoch": total_epochs,
                    "stage": "finetune",
                    "train_loss": tr["loss"],
                    "train_acc": tr["acc"],
                    "train_macro_f1": tr["macro_f1"],
                    "val_loss": va["loss"],
                    "val_acc": va["acc"],
                    "val_macro_f1": va["macro_f1"],
                    "seconds": dt,
                }
            )
            mark = " *best*" if saved else ""
            print(
                f"Epoch {total_epochs:02d} [finetune] | "
                f"train loss={tr['loss']:.4f} acc={tr['acc']:.3f} f1={tr['macro_f1']:.3f} | "
                f"val loss={va['loss']:.4f} acc={va['acc']:.3f} f1={va['macro_f1']:.3f} ({dt:.1f}s){mark}"
            )

            if epochs_without_improve >= patience:
                print(f"Early stopping triggered after {patience} epochs without val macro-F1 improvement.")
                break

    history_df = pd.DataFrame(history)
    history_df.to_csv(artifacts_dir / "training_history.csv", index=False)
    plot_training_curves(history_df, artifacts_dir / "training_curves.png")

    # Load best checkpoint and evaluate on patient-disjoint held-out test set
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    test_df = splits_df[splits_df["split"] == "test"].reset_index(drop=True)

    print(f"\nEvaluating best checkpoint (epoch {best_epoch}, val macro-F1={best_val_f1:.4f}) on held-out test set...")
    test_metrics = evaluate_and_save(
        model=model,
        loader=loaders["test"],
        test_df=test_df,
        class_names=list(data_cfg["class_names"]),
        image_size=int(data_cfg["image_size"]),
        device=device,
        output_dir=artifacts_dir,
    )
    print(
        f"Test Results -> Accuracy: {test_metrics['accuracy']:.4f} | "
        f"Macro F1: {test_metrics['macro_f1']:.4f} | "
        f"Weighted F1: {test_metrics['weighted_f1']:.4f} | "
        f"ROC-AUC (OvR): {test_metrics['roc_auc_ovr_macro']}"
    )
    return test_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pretrained CNN on BI2K-3 bronchoscopic dataset.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    parser.add_argument("--data-dir", type=str, default=None, help="Override dataset root directory.")
    parser.add_argument("--backbone", type=str, default=None, help="Override timm backbone name.")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="Override warmup epochs.")
    parser.add_argument("--finetune-epochs", type=int, default=None, help="Override fine-tune epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--force-resplit", action="store_true", help="Regenerate splits.csv.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.data_dir is not None:
        cfg["data"]["data_dir"] = str(Path(args.data_dir).resolve())
    if args.backbone is not None:
        cfg["model"]["backbone"] = args.backbone
    if args.warmup_epochs is not None:
        cfg["training"]["warmup_epochs"] = args.warmup_epochs
    if args.finetune_epochs is not None:
        cfg["training"]["finetune_epochs"] = args.finetune_epochs
    if args.batch_size is not None:
        cfg["training"]["batch_size"] = args.batch_size

    train_pipeline(cfg, force_resplit=args.force_resplit)


if __name__ == "__main__":
    main()
