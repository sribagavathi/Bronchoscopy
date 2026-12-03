"""CLI script to evaluate a saved BI2K-3 checkpoint on the test (or val) split."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from src.config import load_config
from src.data import build_dataloaders, verify_no_patient_leakage
from src.evaluate import evaluate_and_save
from src.model import build_cnn_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved BI2K-3 checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to checkpoint (.pt).")
    parser.add_argument("--splits-csv", type=str, default=None, help="Path to splits.csv.")
    parser.add_argument("--split", type=str, default="test", choices=("train", "val", "test"))
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for evaluation artifacts.")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(cfg["output"]["checkpoint_path"])
    splits_path = Path(args.splits_csv) if args.splits_csv else Path(cfg["data"]["splits_csv"])
    out_dir = Path(args.output_dir) if args.output_dir else Path(cfg["output"]["artifacts_dir"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)

    splits_df = pd.read_csv(splits_path)
    verify_no_patient_leakage(splits_df)

    image_size = int(ckpt["image_size"])
    class_names = list(ckpt["class_names"])
    model = build_cnn_model(
        backbone=str(ckpt["backbone"]),
        num_classes=int(ckpt["num_classes"]),
        pretrained=False,
        dropout=float(ckpt.get("dropout", 0.3)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    loaders = build_dataloaders(
        splits_df,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=int(cfg["data"]["num_workers"]),
    )
    eval_df = splits_df[splits_df["split"] == args.split].reset_index(drop=True)
    metrics = evaluate_and_save(
        model=model,
        loader=loaders[args.split],
        test_df=eval_df,
        class_names=class_names,
        image_size=image_size,
        device=device,
        output_dir=out_dir,
    )
    print(
        f"[{args.split}] Accuracy={metrics['accuracy']:.4f} | "
        f"Macro F1={metrics['macro_f1']:.4f} | "
        f"Weighted F1={metrics['weighted_f1']:.4f} | "
        f"ROC-AUC (OvR)={metrics['roc_auc_ovr_macro']}"
    )


if __name__ == "__main__":
    main()
