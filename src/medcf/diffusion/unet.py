"""Baseline convolutional U-Net for pixel-space diffusion.

This is a deliberately small U-Net carried over from the project's first
prototype. It is only used to keep the Phase 0 pipeline runnable end to end;
Phase 2 replaces it with a Ho et al. / improved-DDPM style architecture
(residual blocks, GroupNorm, per-block time/class conditioning and attention).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SmallUNet(nn.Module):
    """Three-level U-Net with a time embedding injected at the bottleneck."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int | None = None,
        base_channels: int = 64,
        time_dim: int = 128,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        out_channels = out_channels or in_channels
        self.time_scale = float(time_scale)

        self.time_embedding = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim),
        )

        self.encoder1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(base_channels, base_channels, 3, padding=1),
            nn.ReLU(),
        )
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 4, stride=2, padding=1)
        self.encoder2 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(base_channels * 2, base_channels * 2, 3, padding=1),
            nn.ReLU(),
        )
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 4, stride=2, padding=1)
        self.bottleneck = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(base_channels * 4, base_channels * 4, 3, padding=1),
            nn.ReLU(),
        )

        self.time_projection = nn.Linear(time_dim, base_channels * 4)
        self.up1 = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 2, 4, stride=2, padding=1
        )
        self.decoder1 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(base_channels * 4, base_channels * 2, 3, padding=1),
            nn.ReLU(),
        )
        self.up2 = nn.ConvTranspose2d(
            base_channels * 2, base_channels, 4, stride=2, padding=1
        )
        self.decoder2 = nn.Sequential(
            nn.ReLU(),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.ReLU(),
        )
        self.output = nn.Conv2d(base_channels, out_channels, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the noise (or other target) for ``x`` at timesteps ``t``."""
        time = t.float().unsqueeze(1) / self.time_scale
        time = self.time_embedding(time)

        e1 = self.encoder1(x)
        e2 = self.encoder2(self.down1(e1))
        bottleneck = self.bottleneck(self.down2(e2))

        time_emb = self.time_projection(time)
        bottleneck = bottleneck + time_emb[:, :, None, None]

        d1 = self.up1(bottleneck)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.decoder1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.decoder2(d2)
        return self.output(d2)


__all__ = ["SmallUNet"]
