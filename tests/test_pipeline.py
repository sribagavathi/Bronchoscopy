"""Unit and integration tests for BI2K-3 data splitting, model, Grad-CAM, and inference."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.data import (
    BronchoscopyDataset,
    build_transforms,
    compute_class_weights,
    create_patient_grouped_splits,
    scan_dataset,
    verify_no_patient_leakage,
)
from src.gradcam import GradCAM, overlay_gradcam
from src.inference import BronchoscopyPredictor
from src.model import build_cnn_model, count_parameters, set_backbone_trainable


def _create_synthetic_dataset(root: Path) -> Path:
    rng = np.random.default_rng(7)
    # Create patients including overlapping patient IDs between class 0 and classes 1/2
    specs = [
        (0, "p1", 4),
        (1, "p1", 3),
        (0, "p2", 5),
        (2, "p2", 4),
        (0, "p3", 3),
        (1, "p4", 4),
        (2, "p5", 5),
        (0, "p6", 4),
        (1, "p7", 3),
        (2, "p8", 4),
        (0, "p9", 4),
        (1, "p10", 3),
        (2, "p11", 4),
    ]
    for label, pid, count in specs:
        folder = root / str(label) / pid
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(folder / f"img_{i}.jpg")
    return root


def test_patient_grouped_splits_zero_leakage(tmp_path: Path) -> None:
    ds_root = _create_synthetic_dataset(tmp_path / "BI2K_3")
    df = scan_dataset(ds_root, ["Normal", "Benign", "Malignant"])
    assert len(df) == 50

    splits_df = create_patient_grouped_splits(df, 0.70, 0.15, 0.15, seed=42)
    verify_no_patient_leakage(splits_df)
    assert set(splits_df["split"].unique()) == {"train", "val", "test"}

    # Check shared patients p1 and p2 never span multiple splits
    for pid in ("p1", "p2"):
        assert splits_df.loc[splits_df["patient_id"] == pid, "split"].nunique() == 1


def test_verify_no_patient_leakage_raises() -> None:
    bad_df = pd.DataFrame(
        {
            "filepath": ["a.jpg", "b.jpg"],
            "label": [0, 1],
            "class_name": ["Normal", "Benign"],
            "patient_id": ["p1", "p1"],
            "split": ["train", "test"],
        }
    )
    with pytest.raises(ValueError, match="Patient leakage"):
        verify_no_patient_leakage(bad_df)


def test_dataset_and_class_weights(tmp_path: Path) -> None:
    ds_root = _create_synthetic_dataset(tmp_path / "BI2K_3")
    df = scan_dataset(ds_root, ["Normal", "Benign", "Malignant"])
    train_tf, eval_tf = build_transforms(image_size=128)
    ds = BronchoscopyDataset(df.head(4), transform=train_tf)
    img_t, label = ds[0]
    assert img_t.shape == (3, 128, 128)
    assert isinstance(label, int)

    ds_eval = BronchoscopyDataset(df.head(4), transform=eval_tf)
    eval_t, _ = ds_eval[0]
    assert eval_t.shape == (3, 128, 128)

    weights = compute_class_weights([0, 0, 0, 1, 2], num_classes=3)
    assert weights.shape == (3,)
    assert weights[1] > weights[0]


def test_model_freeze_gradcam_and_predictor(tmp_path: Path) -> None:
    model = build_cnn_model("resnet18", num_classes=3, pretrained=False, dropout=0.2)
    set_backbone_trainable(model, False)
    total_p, trainable_frozen = count_parameters(model.parameters())
    assert 0 < trainable_frozen < total_p

    set_backbone_trainable(model, True)
    _, trainable_unfrozen = count_parameters(model.parameters())
    assert trainable_unfrozen == total_p

    gradcam = GradCAM(model)
    try:
        x = torch.randn(1, 3, 128, 128)
        cam, pred_idx, probs = gradcam.generate(x)
        assert cam.ndim == 2
        assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
        assert 0 <= pred_idx < 3
        assert np.isclose(probs.sum(), 1.0, atol=1e-4)
    finally:
        gradcam.close()

    # Save checkpoint and test BronchoscopyPredictor end-to-end
    ckpt_path = tmp_path / "ckpt.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "backbone": "resnet18",
            "num_classes": 3,
            "class_names": ["Normal", "Benign", "Malignant"],
            "image_size": 128,
            "dropout": 0.2,
        },
        ckpt_path,
    )
    sample_img = Image.fromarray(np.zeros((96, 96, 3), dtype=np.uint8))
    overlay = overlay_gradcam(sample_img, np.ones((4, 4), dtype=np.float32) * 0.5)
    assert overlay.size == (96, 96)

    predictor = BronchoscopyPredictor(ckpt_path, device="cpu")
    try:
        res = predictor.predict_pil(sample_img)
        assert res["predicted_class"] in {"Normal", "Benign", "Malignant"}
        assert set(res["probabilities"].keys()) == {"Normal", "Benign", "Malignant"}
        assert res["overlay_image"].size == (96, 96)
    finally:
        predictor.close()
