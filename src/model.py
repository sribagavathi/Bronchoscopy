"""Pretrained CNN model builder and transfer-learning parameter utilities."""

from __future__ import annotations

from typing import Iterable

import timm
import torch
from torch import nn

SUPPORTED_BACKBONES = (
    "efficientnet_b0",
    "densenet121",
    "resnet18",
    "resnet34",
    "resnet50",
    "convnext_tiny",
    "mobilenetv3_large_100",
)


def build_cnn_model(
    backbone: str = "efficientnet_b0",
    num_classes: int = 3,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Create a pretrained timm CNN configured for bronchoscopic classification."""
    model = timm.create_model(
        backbone,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=dropout,
    )
    return model


def get_classifier_param_ids(model: nn.Module) -> set[int]:
    """Return parameter object ids belonging to the model's classification head."""
    classifier = model.get_classifier() if hasattr(model, "get_classifier") else None
    if isinstance(classifier, nn.Module):
        return {id(p) for p in classifier.parameters()}
    # Fallback by common attribute names
    for attr in ("classifier", "fc", "head"):
        module = getattr(model, attr, None)
        if isinstance(module, nn.Module):
            return {id(p) for p in module.parameters()}
    return set()


def split_backbone_and_head_params(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Split model parameters into (backbone_params, head_params)."""
    head_ids = get_classifier_param_ids(model)
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for param in model.parameters():
        if id(param) in head_ids:
            head_params.append(param)
        else:
            backbone_params.append(param)
    return backbone_params, head_params


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze backbone parameters while keeping the head trainable."""
    backbone_params, head_params = split_backbone_and_head_params(model)
    for param in backbone_params:
        param.requires_grad = trainable
    for param in head_params:
        param.requires_grad = True


def count_parameters(params: Iterable[nn.Parameter]) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    param_list = list(params)
    total = sum(p.numel() for p in param_list)
    trainable = sum(p.numel() for p in param_list if p.requires_grad)
    return total, trainable
