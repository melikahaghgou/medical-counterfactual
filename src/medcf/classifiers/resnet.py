"""ResNet18 classifier that operates on the diffusion models' image space.

Resizing and ImageNet normalisation happen *inside* ``forward`` so callers can
pass raw ``[-1, 1]`` diffusion tensors of the configured size and still
backpropagate through the whole classifier (required for guidance).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

from medcf import NUM_CLASSES


class ResNet18Classifier(nn.Module):
    """ResNet18 with a linear head and input-space adaptation inside forward.

    Parameters
    ----------
    freeze_backbone:
        Freeze all layers except the classification head. When frozen, the
        backbone's BatchNorm layers are kept in eval mode even if the module is
        switched to ``train()``; otherwise their running statistics would drift
        and silently change the frozen feature extractor.
    normalize_input:
        Interpret inputs as ``[-1, 1]`` and convert to ImageNet statistics
        inside ``forward``.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        input_size: int = 64,
        imagenet_size: int = 224,
        normalize_input: bool = True,
    ) -> None:
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        self.model = resnet18(weights=weights)
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)

        self.freeze_backbone = freeze_backbone
        self.input_size = int(input_size)
        self.imagenet_size = int(imagenet_size)
        self.normalize_input = normalize_input

        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

        if freeze_backbone:
            self.freeze_backbone_parameters()

    def freeze_backbone_parameters(self) -> None:
        """Freeze every parameter except the final linear layer."""
        for parameter in self.model.parameters():
            parameter.requires_grad = False
        for parameter in self.model.fc.parameters():
            parameter.requires_grad = True

    def train(self, mode: bool = True) -> "ResNet18Classifier":
        """Set train/eval mode while protecting frozen BatchNorm statistics."""
        super().train(mode)
        if self.freeze_backbone and mode:
            for module in self.model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for ``[-1, 1]`` images of any square size."""
        if self.normalize_input:
            x = (x + 1.0) / 2.0
        if x.shape[-1] != self.imagenet_size or x.shape[-2] != self.imagenet_size:
            x = F.interpolate(
                x,
                size=(self.imagenet_size, self.imagenet_size),
                mode="bilinear",
                align_corners=False,
            )
        if self.normalize_input:
            x = (x - self.imagenet_mean) / self.imagenet_std
        return self.model(x)


__all__ = ["ResNet18Classifier"]
