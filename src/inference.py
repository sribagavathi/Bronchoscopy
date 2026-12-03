"""Reusable inference and Grad-CAM predictor for saved checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image

from src.data import build_transforms
from src.gradcam import GradCAM, overlay_gradcam
from src.model import build_cnn_model


class BronchoscopyPredictor:
    """Load a trained BI2K-3 checkpoint and predict class probabilities + Grad-CAM."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)

        self.backbone: str = str(ckpt["backbone"])
        self.num_classes: int = int(ckpt["num_classes"])
        self.class_names: list[str] = list(ckpt["class_names"])
        self.image_size: int = int(ckpt["image_size"])
        dropout = float(ckpt.get("dropout", 0.3))

        self.model = build_cnn_model(
            backbone=self.backbone,
            num_classes=self.num_classes,
            pretrained=False,
            dropout=dropout,
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        _, self.eval_tf = build_transforms(image_size=self.image_size)
        self.gradcam = GradCAM(self.model)

    def predict_pil(self, image: Image.Image, target_class: int | None = None) -> dict[str, Any]:
        """Run prediction and Grad-CAM on a PIL image."""
        rgb = image.convert("RGB")
        tensor = self.eval_tf(rgb).unsqueeze(0).to(self.device)
        cam, used_idx, probs = self.gradcam.generate(tensor, class_idx=target_class)
        pred_idx = int(probs.argmax())
        overlay = overlay_gradcam(rgb, cam)

        prob_map = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        return {
            "predicted_label": pred_idx,
            "predicted_class": self.class_names[pred_idx],
            "confidence": float(probs[pred_idx]),
            "probabilities": prob_map,
            "gradcam_target_class": self.class_names[used_idx],
            "overlay_image": overlay,
        }

    def predict_file(self, image_path: str | Path, target_class: int | None = None) -> dict[str, Any]:
        """Load an image file from disk and run prediction + Grad-CAM."""
        with Image.open(image_path) as img:
            result = self.predict_pil(img, target_class=target_class)
        result["filepath"] = str(Path(image_path).resolve())
        return result

    def close(self) -> None:
        self.gradcam.close()
