"""Denoising diffusion probabilistic model (epsilon prediction).

Phase 0 wraps the baseline U-Net with the standard noise-prediction objective.
Phase 2 extends this with class conditioning, classifier-free guidance, EMA and
mixed precision; the public methods ``predict_eps`` and ``training_loss`` are
kept stable so the training script can stay mostly unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from medcf.diffusion.schedules import DiffusionSchedule


class DDPM(nn.Module):
    """A minimal epsilon-prediction DDPM around a configurable denoiser."""

    def __init__(
        self,
        denoiser: nn.Module,
        schedule: DiffusionSchedule,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.schedule = schedule

    def _sync_schedule(self, device: torch.device) -> None:
        if self.schedule.betas.device != device:
            self.schedule.to(device)

    def predict_eps(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Predict the noise added to ``x_t`` at timesteps ``t``."""
        return self.denoiser(x_t, t)

    def training_loss(
        self,
        x0: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the mean squared noise-prediction loss for a clean batch."""
        self._sync_schedule(x0.device)
        if timesteps is None:
            timesteps = torch.randint(
                0, self.schedule.num_timesteps, (x0.shape[0],), device=x0.device
            )
        if noise is None:
            noise = torch.randn_like(x0)

        x_t = self.schedule.q_sample(x0, timesteps, noise)
        predicted = self.predict_eps(x_t, timesteps)
        return F.mse_loss(predicted, noise)

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        """Alias for :meth:`training_loss` so the module is trainable directly."""
        return self.training_loss(x0)


__all__ = ["DDPM"]
