"""Helpers shared by classifier training and evaluation scripts."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn

from medcf import CLASSES
from medcf.classifiers.resnet import ResNet18Classifier
from medcf.data import class_counts


def compute_class_weights(
    records: Sequence[dict[str, str]],
    classes: Sequence[str] = CLASSES,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return inverse-frequency class weights from the *training* split only."""
    counts = class_counts(records, classes)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("cannot compute class weights from an empty split")
    weights = []
    for name in classes:
        count = counts[name]
        weights.append(0.0 if count == 0 else total / (len(classes) * count))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def build_optimizer(
    model: nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.0,
    backbone_lr_scale: float = 1.0,
) -> torch.optim.Optimizer:
    """Build an AdamW optimizer with an optional lower backbone learning rate.

    For a ResNet18 with an unfrozen backbone the convolutional parameters use
    ``lr * backbone_lr_scale`` while the linear head uses ``lr``.
    """
    if isinstance(model, ResNet18Classifier) and not model.freeze_backbone:
        backbone = [
            parameter
            for name, parameter in model.model.named_parameters()
            if not name.startswith("fc.") and parameter.requires_grad
        ]
        head = [parameter for parameter in model.model.fc.parameters()]
        groups = [
            {"params": backbone, "lr": lr * backbone_lr_scale},
            {"params": head, "lr": lr},
        ]
    else:
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        groups = [{"params": trainable, "lr": lr}]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay)


def config_value(config: dict[str, Any], key: str, default: Any = None) -> Any:
    """Read a dotted config value (thin wrapper for readability in scripts)."""
    node: Any = config
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


__all__ = ["compute_class_weights", "build_optimizer", "config_value"]
