"""Build diffusion models from a run config.

Phase 0 only knows the baseline ``small_unet`` architecture. Phase 2 adds the
improved pixel-space U-Net for model A and the diffusers ``UNet2DModel`` for
model B behind this same factory.
"""

from __future__ import annotations

from typing import Any

from medcf.diffusion.model import DDPM
from medcf.diffusion.schedules import make_schedule
from medcf.diffusion.unet import SmallUNet


def build_diffusion_model(config: dict[str, Any]) -> DDPM:
    """Build a :class:`DDPM` (denoiser + schedule) from a config."""
    model_cfg = config.get("model", config)
    arch = str(model_cfg.get("arch", "small_unet")).lower()
    num_timesteps = int(model_cfg.get("num_timesteps", 1000))

    if arch in {"small_unet", "unet"}:
        denoiser = SmallUNet(
            in_channels=int(model_cfg.get("in_channels", 3)),
            out_channels=int(model_cfg.get("out_channels", 3)),
            base_channels=int(model_cfg.get("base_channels", 64)),
            time_dim=int(model_cfg.get("time_dim", 128)),
            time_scale=float(model_cfg.get("time_scale", num_timesteps)),
        )
    else:
        raise ValueError(f"unknown diffusion architecture: {arch!r}")

    schedule = make_schedule(
        schedule=str(model_cfg.get("schedule", "linear")),
        num_timesteps=num_timesteps,
        linear_start=float(model_cfg.get("linear_start", 1e-4)),
        linear_end=float(model_cfg.get("linear_end", 0.02)),
        cosine_s=float(model_cfg.get("cosine_s", 0.008)),
    )
    return DDPM(denoiser=denoiser, schedule=schedule)


__all__ = ["build_diffusion_model"]
