"""Grad-CAM explainability for bronchoscopic CNN predictions."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from matplotlib import colormaps
from torch import nn


def find_last_conv_layer(model: nn.Module) -> nn.Module:
    """Locate the final spatial Conv2d layer in a CNN backbone."""
    last_conv: nn.Module | None = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("No Conv2d layer found in model for Grad-CAM.")
    return last_conv


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps using tensor gradient hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or find_last_conv_layer(model)
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._hook = self.target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self._activations = output
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int | None = None,
    ) -> tuple[np.ndarray, int, np.ndarray]:
        """Return (cam_heatmap_0_to_1, target_class_idx, class_probabilities)."""
        was_training = self.model.training
        self.model.eval()
        self._activations = None
        self._gradients = None

        x = input_tensor.clone().detach().requires_grad_(True)
        logits = self.model(x)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        if class_idx is None:
            class_idx = int(np.argmax(probs))

        self.model.zero_grad(set_to_none=True)
        score = logits[0, class_idx]
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM failed to capture activations or gradients.")

        acts = self._activations.detach()[0]  # (C, H, W)
        grads = self._gradients.detach()[0]  # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.sum(weights * acts, dim=0)
        cam = F.relu(cam)

        cam_np = cam.cpu().numpy()
        max_val = float(cam_np.max())
        if max_val > 1e-8:
            cam_np = cam_np / max_val
        else:
            cam_np = np.zeros_like(cam_np)

        if was_training:
            self.model.train()

        return cam_np, class_idx, probs

    def close(self) -> None:
        """Remove forward hook."""
        self._hook.remove()


def overlay_gradcam(
    original_image: Image.Image,
    cam: np.ndarray,
    alpha: float = 0.45,
    colormap_name: str = "jet",
) -> Image.Image:
    """Resize CAM heatmap to original image dimensions and alpha-blend overlay."""
    rgb = original_image.convert("RGB")
    width, height = rgb.size

    cam_img = Image.fromarray(np.uint8(np.clip(cam, 0.0, 1.0) * 255), mode="L")
    cam_resized = np.asarray(cam_img.resize((width, height), resample=Image.BILINEAR), dtype=np.float32) / 255.0

    cmap = colormaps.get_cmap(colormap_name)
    heatmap_rgb = np.uint8(cmap(cam_resized)[:, :, :3] * 255)

    orig_np = np.asarray(rgb, dtype=np.float32)
    blended = np.clip((1.0 - alpha) * orig_np + alpha * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(blended)
