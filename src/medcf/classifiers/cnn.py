"""Small convolutional classifier carried over from the original project."""

from __future__ import annotations

import torch
import torch.nn as nn

from medcf import NUM_CLASSES


class SkinLesionClassifier(nn.Module):
    """A four-block CNN with global average pooling.

    The model accepts images in the diffusion models' ``[-1, 1]`` space. It is
    fully convolutional plus adaptive pooling, so it is resolution agnostic,
    and it is differentiable end to end (needed for classifier guidance).
    """

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of ``[-1, 1]`` images."""
        return self.classifier(self.features(x))


__all__ = ["SkinLesionClassifier"]
