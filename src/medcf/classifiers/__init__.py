"""Diagnostic classifiers that counterfactual explanations are computed against."""

from __future__ import annotations

from typing import Any

from medcf import NUM_CLASSES
from medcf.classifiers.cnn import SkinLesionClassifier
from medcf.classifiers.resnet import ResNet18Classifier

__all__ = [
    "SkinLesionClassifier",
    "ResNet18Classifier",
    "build_classifier",
]


def build_classifier(
    config: dict[str, Any],
    num_classes: int = NUM_CLASSES,
) -> Any:
    """Build a classifier from a config's ``model`` section.

    ``config`` may either be the full run config (with a ``model`` mapping) or
    the model mapping itself. The ``arch`` key selects the architecture.
    """
    model_cfg = config.get("model", config)
    arch = str(model_cfg.get("arch", "cnn")).lower()
    classes = int(model_cfg.get("num_classes", num_classes))

    if arch in {"cnn", "small_cnn", "skin_lesion_cnn"}:
        return SkinLesionClassifier(num_classes=classes)

    if arch in {"resnet18", "resnet"}:
        return ResNet18Classifier(
            num_classes=classes,
            pretrained=bool(model_cfg.get("pretrained", True)),
            freeze_backbone=bool(model_cfg.get("freeze_backbone", False)),
            input_size=int(model_cfg.get("input_size", 64)),
            imagenet_size=int(model_cfg.get("imagenet_size", 224)),
            normalize_input=bool(model_cfg.get("normalize_input", True)),
        )

    raise ValueError(f"unknown classifier architecture: {arch!r}")
