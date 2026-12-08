"""Forward/reverse diffusion schedules.

The forward process is

    q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) x_0, (1 - alpha_bar_t) I)

with ``alpha_t = 1 - beta_t`` and ``alpha_bar_t = prod_{s<=t} alpha_s``.
This module pre-computes every quantity needed by training and sampling and
exposes the helpers used by the samplers and the counterfactual code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields

import torch


def _linear_betas(
    num_timesteps: int,
    linear_start: float,
    linear_end: float,
) -> torch.Tensor:
    return torch.linspace(linear_start, linear_end, num_timesteps, dtype=torch.float64)


def _cosine_betas(num_timesteps: int, cosine_s: float = 0.008) -> torch.Tensor:
    """Cosine schedule of Nichol & Dhariwal (2021)."""
    steps = num_timesteps + 1
    t = torch.linspace(0, num_timesteps, steps, dtype=torch.float64) / num_timesteps
    f = torch.cos((t + cosine_s) / (1.0 + cosine_s) * math.pi / 2.0) ** 2
    alphas_cumprod = f / f[0]
    betas = 1.0 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(min=1e-5, max=0.999)


def make_betas(
    schedule: str = "linear",
    num_timesteps: int = 1000,
    linear_start: float = 1e-4,
    linear_end: float = 0.02,
    cosine_s: float = 0.008,
) -> torch.Tensor:
    """Return the per-step betas for a named noise schedule."""
    if num_timesteps < 1:
        raise ValueError("num_timesteps must be positive")
    schedule = schedule.lower()
    if schedule == "linear":
        betas = _linear_betas(num_timesteps, linear_start, linear_end)
    elif schedule == "cosine":
        betas = _cosine_betas(num_timesteps, cosine_s)
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    return betas.float()


def _extract(values: torch.Tensor, timesteps: torch.Tensor, ndim: int) -> torch.Tensor:
    """Gather ``values[t]`` for each ``t`` and reshape for broadcasting."""
    gathered = values.gather(0, timesteps.long())
    return gathered.reshape(-1, *([1] * (ndim - 1)))


@dataclass
class DiffusionSchedule:
    """Pre-computed coefficients for one noise schedule.

    All tensors have shape ``(num_timesteps,)`` and live on the device they are
    moved to with :meth:`to`.
    """

    num_timesteps: int
    schedule: str
    betas: torch.Tensor
    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    sqrt_one_minus_alphas_cumprod: torch.Tensor
    posterior_variance: torch.Tensor
    posterior_log_variance_clipped: torch.Tensor
    posterior_mean_coef1: torch.Tensor
    posterior_mean_coef2: torch.Tensor

    @classmethod
    def build(
        cls,
        schedule: str = "linear",
        num_timesteps: int = 1000,
        linear_start: float = 1e-4,
        linear_end: float = 0.02,
        cosine_s: float = 0.008,
    ) -> "DiffusionSchedule":
        betas = make_betas(
            schedule=schedule,
            num_timesteps=num_timesteps,
            linear_start=linear_start,
            linear_end=linear_end,
            cosine_s=cosine_s,
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1), alphas_cumprod[:-1]], dim=0
        )

        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_variance = posterior_variance.clamp(min=1e-20)

        posterior_mean_coef1 = (
            betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )
        posterior_mean_coef2 = (
            (1.0 - alphas_cumprod_prev)
            * torch.sqrt(alphas)
            / (1.0 - alphas_cumprod)
        )

        return cls(
            num_timesteps=num_timesteps,
            schedule=schedule,
            betas=betas,
            alphas=alphas,
            alphas_cumprod=alphas_cumprod,
            alphas_cumprod_prev=alphas_cumprod_prev,
            sqrt_alphas_cumprod=torch.sqrt(alphas_cumprod),
            sqrt_one_minus_alphas_cumprod=torch.sqrt(1.0 - alphas_cumprod),
            posterior_variance=posterior_variance,
            posterior_log_variance_clipped=torch.log(posterior_variance),
            posterior_mean_coef1=posterior_mean_coef1,
            posterior_mean_coef2=posterior_mean_coef2,
        )

    def to(self, device: torch.device | str) -> "DiffusionSchedule":
        """Move all coefficient tensors to ``device`` in place and return self."""
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                setattr(self, field.name, value.to(device))
        return self

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sample ``x_t`` from ``q(x_t | x_0)``."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, timesteps, x_start.ndim)
        sqrt_1mab = _extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.ndim
        )
        return sqrt_ab * x_start + sqrt_1mab * noise

    def predict_x0_from_eps(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        """Recover the predicted clean image from predicted noise."""
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, timesteps, x_t.ndim)
        sqrt_1mab = _extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_t.ndim
        )
        return (x_t - sqrt_1mab * eps) / sqrt_ab

    def predict_eps_from_x0(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        x0: torch.Tensor,
    ) -> torch.Tensor:
        """Recover the implied noise from a clean-image prediction."""
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, timesteps, x_t.ndim)
        sqrt_1mab = _extract(
            self.sqrt_one_minus_alphas_cumprod, timesteps, x_t.ndim
        )
        return (x_t - sqrt_ab * x0) / sqrt_1mab

    def posterior_mean(
        self,
        x_start: torch.Tensor,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        """Mean of ``q(x_{t-1} | x_t, x_0)``."""
        coef1 = _extract(self.posterior_mean_coef1, timesteps, x_t.ndim)
        coef2 = _extract(self.posterior_mean_coef2, timesteps, x_t.ndim)
        return coef1 * x_start + coef2 * x_t


def make_schedule(
    schedule: str = "linear",
    num_timesteps: int = 1000,
    linear_start: float = 1e-4,
    linear_end: float = 0.02,
    cosine_s: float = 0.008,
    device: torch.device | str | None = None,
) -> DiffusionSchedule:
    """Convenience wrapper around :meth:`DiffusionSchedule.build`."""
    diffusion_schedule = DiffusionSchedule.build(
        schedule=schedule,
        num_timesteps=num_timesteps,
        linear_start=linear_start,
        linear_end=linear_end,
        cosine_s=cosine_s,
    )
    if device is not None:
        diffusion_schedule.to(device)
    return diffusion_schedule


__all__ = [
    "DiffusionSchedule",
    "make_betas",
    "make_schedule",
]
