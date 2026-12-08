"""Sampling routines for the DDPM models.

``ddpm_sample`` runs the full ancestral reverse process. ``ddim_sample`` runs
the deterministic (or ``eta``-stochastic) DDIM update and can use far fewer
steps; Phase 2 adds DDIM inversion on top of the same update.
"""

from __future__ import annotations

import torch

from medcf.diffusion.schedules import DiffusionSchedule


def _extract(values: torch.Tensor, timesteps: torch.Tensor, ndim: int) -> torch.Tensor:
    gathered = values.gather(0, timesteps.long())
    return gathered.reshape(-1, *([1] * (ndim - 1)))


@torch.no_grad()
def ddpm_sample(
    model,
    schedule: DiffusionSchedule,
    shape: tuple[int, ...],
    device: torch.device | str,
    generator: torch.Generator | None = None,
    start_timestep: int | None = None,
    initial: torch.Tensor | None = None,
) -> torch.Tensor:
    """Ancestral DDPM sampling from noise (or from ``initial`` at ``start_timestep``)."""
    schedule.to(device)
    t_start = schedule.num_timesteps - 1 if start_timestep is None else start_timestep
    if initial is None:
        x = torch.randn(shape, device=device, generator=generator)
    else:
        x = initial.to(device)

    for step in range(t_start, -1, -1):
        t = torch.full((shape[0],), step, device=device, dtype=torch.long)
        eps = model.predict_eps(x, t)
        x0 = schedule.predict_x0_from_eps(x, t, eps).clamp(-1.0, 1.0)
        mean = schedule.posterior_mean(x0, x, t)
        if step > 0:
            noise = torch.randn(
                x.shape, device=device, generator=generator, dtype=x.dtype
            )
            variance = _extract(schedule.posterior_variance, t, x.ndim)
            x = mean + torch.sqrt(variance) * noise
        else:
            x = mean
    return x


@torch.no_grad()
def ddim_sample(
    model,
    schedule: DiffusionSchedule,
    shape: tuple[int, ...],
    device: torch.device | str,
    num_steps: int = 50,
    eta: float = 0.0,
    generator: torch.Generator | None = None,
    start_timestep: int | None = None,
    initial: torch.Tensor | None = None,
) -> torch.Tensor:
    """DDIM sampling with ``num_steps`` denoising steps and stochasticity ``eta``."""
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    schedule.to(device)
    t_start = schedule.num_timesteps - 1 if start_timestep is None else start_timestep

    if initial is None:
        x = torch.randn(shape, device=device, generator=generator)
    else:
        x = initial.to(device)

    seq = torch.linspace(t_start, 0, num_steps, device=device).round().long()
    for index in range(num_steps):
        step = int(seq[index].item())
        t = torch.full((shape[0],), step, device=device, dtype=torch.long)
        eps = model.predict_eps(x, t)
        x0 = schedule.predict_x0_from_eps(x, t, eps).clamp(-1.0, 1.0)

        if index + 1 < num_steps:
            prev_step = int(seq[index + 1].item())
            alpha_bar_prev = schedule.alphas_cumprod[prev_step]
        else:
            alpha_bar_prev = torch.tensor(1.0, device=device)

        alpha_bar_t = schedule.alphas_cumprod[step]
        sigma = eta * torch.sqrt(
            (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_t)
            * (1.0 - alpha_bar_t / alpha_bar_prev)
        )
        direction = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma**2, min=0.0))
        x = torch.sqrt(alpha_bar_prev) * x0 + direction * eps
        if sigma > 0 and index + 1 < num_steps:
            noise = torch.randn(
                x.shape, device=device, generator=generator, dtype=x.dtype
            )
            x = x + sigma * noise
    return x


__all__ = ["ddpm_sample", "ddim_sample"]
