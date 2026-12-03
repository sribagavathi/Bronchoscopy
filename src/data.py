"""Dataset scanning, patient-disjoint stratified splitting, and PyTorch datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def scan_dataset(data_dir: str | Path, class_names: Sequence[str]) -> pd.DataFrame:
    """Scan BI2K_3 folder structure `data_dir/<label>/<patient_id>/*.jpg` into a DataFrame."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    records: list[dict[str, object]] = []
    for label_idx, class_name in enumerate(class_names):
        class_dir = root / str(label_idx)
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Expected class directory missing: {class_dir}")

        for entry in sorted(class_dir.iterdir()):
            if entry.is_dir():
                patient_id = entry.name
                for img_path in sorted(entry.rglob("*")):
                    if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                        records.append(
                            {
                                "filepath": str(img_path.resolve()),
                                "label": label_idx,
                                "class_name": class_name,
                                "patient_id": patient_id,
                            }
                        )
            elif entry.is_file() and entry.suffix.lower() in IMAGE_EXTENSIONS:
                records.append(
                    {
                        "filepath": str(entry.resolve()),
                        "label": label_idx,
                        "class_name": class_name,
                        "patient_id": f"ungrouped_{entry.stem}",
                    }
                )

    df = pd.DataFrame(records)
    if df.empty:
        raise ValueError(f"No images found under {root}")
    return df


def create_patient_grouped_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each patient_id exclusively to train, val, or test while balancing class counts."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-5):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    num_classes = int(df["label"].max()) + 1
    total_per_class = np.bincount(df["label"].to_numpy(), minlength=num_classes).astype(float)
    split_names = ("train", "val", "test")
    ratios = np.array([train_ratio, val_ratio, test_ratio], dtype=float)
    targets = np.outer(ratios, total_per_class)  # shape: (3, num_classes)

    rng = np.random.default_rng(seed)
    patient_groups: list[tuple[str, np.ndarray]] = []
    for pid, grp in df.groupby("patient_id", sort=True):
        counts = np.bincount(grp["label"].to_numpy(), minlength=num_classes).astype(float)
        patient_groups.append((str(pid), counts))

    # Shuffle deterministically, then sort largest-first so large patient clusters place early.
    rng.shuffle(patient_groups)
    patient_groups.sort(key=lambda item: float(item[1].sum()), reverse=True)

    current = np.zeros((3, num_classes), dtype=float)
    patient_to_split: dict[str, str] = {}

    for pid, counts in patient_groups:
        best_idx = 0
        best_score = float("inf")
        for s_idx in range(3):
            candidate = current.copy()
            candidate[s_idx] += counts
            # Normalized squared error relative to per-class targets.
            denom = np.maximum(targets, 1.0)
            score = float(np.sum(((candidate - targets) / denom) ** 2))
            if score < best_score:
                best_score = score
                best_idx = s_idx
        current[best_idx] += counts
        patient_to_split[pid] = split_names[best_idx]

    out = df.copy()
    out["split"] = out["patient_id"].map(patient_to_split)
    return out


def verify_no_patient_leakage(df: pd.DataFrame) -> None:
    """Raise ValueError if any patient_id appears in more than one split."""
    splits_per_patient = df.groupby("patient_id")["split"].nunique()
    leaked = splits_per_patient[splits_per_patient > 1]
    if not leaked.empty:
        raise ValueError(f"Patient leakage detected across splits for {len(leaked)} patients.")


def build_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform) tailored for bronchoscopic RGB frames."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.82, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class BronchoscopyDataset(Dataset):
    """PyTorch Dataset reading bronchoscopic images and integer labels."""

    def __init__(self, df: pd.DataFrame, transform: transforms.Compose | None = None) -> None:
        self.filepaths = df["filepath"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.filepaths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.filepaths[idx]) as img:
            rgb = img.convert("RGB")
        tensor = self.transform(rgb) if self.transform is not None else transforms.ToTensor()(rgb)
        return tensor, self.labels[idx]


def compute_class_weights(labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights for imbalanced training."""
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    splits_df: pd.DataFrame,
    image_size: int = 224,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from a splits DataFrame."""
    train_tf, eval_tf = build_transforms(image_size=image_size)
    loaders: dict[str, DataLoader] = {}
    for split_name, tf, shuffle in (
        ("train", train_tf, True),
        ("val", eval_tf, False),
        ("test", eval_tf, False),
    ):
        sub_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
        ds = BronchoscopyDataset(sub_df, transform=tf)
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
