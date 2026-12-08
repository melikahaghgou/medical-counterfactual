#!/usr/bin/env python3
"""Train a pixel-space DDPM on the training split.

Phase 0 provides the baseline training loop (epsilon prediction, AdamW, mixed
precision, gradient clipping, step-based training and resumable checkpoints).
Phase 2 extends the same script with EMA, class conditioning, per-class sample
grids and periodic evaluation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcf.data import build_dataloaders  # noqa: E402
from medcf.diffusion import build_diffusion_model  # noqa: E402
from medcf.paths import OUTPUTS_DIR, resolve  # noqa: E402
from medcf.utils.checkpoint import load_checkpoint, save_checkpoint  # noqa: E402
from medcf.utils.config import deep_merge, get, load_config  # noqa: E402
from medcf.utils.seed import seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/diffusion_a.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="50 timesteps, three optimisation steps, checkpoint under outputs/smoke",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def apply_smoke_overrides(config: dict) -> dict:
    return deep_merge(
        config,
        {
            "data": {"batch_size": 4, "num_workers": 0, "cache": False},
            "model": {"num_timesteps": 50},
            "train": {
                "steps": 3,
                "log_every": 1,
                "save_every": 10**9,
                "amp": True,
            },
            "output": {
                "checkpoint": str(OUTPUTS_DIR / "smoke" / "diffusion_a.pt"),
                "sample_dir": str(OUTPUTS_DIR / "smoke" / "diffusion_a"),
            },
        },
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.smoke:
        config = apply_smoke_overrides(config)
    if args.seed is not None:
        config["seed"] = args.seed

    seed = int(config.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(args.device)

    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    steps = int(train_cfg.get("steps", 1000))
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    log_every = int(train_cfg.get("log_every", 100))
    save_every = int(train_cfg.get("save_every", 1000))
    amp = bool(train_cfg.get("amp", True)) and device.type == "cuda"

    loaders = build_dataloaders(config, splits=("train",), seed=seed)
    train_loader = loaders["train"]

    model = build_diffusion_model(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 2e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_step = 0
    if args.resume is not None:
        checkpoint = load_checkpoint(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_step = int(checkpoint.get("step", 0))
        print(f"resumed from {resolve(args.resume)} at step {start_step}")

    checkpoint_path = args.checkpoint or get(
        config, "output.checkpoint", "checkpoints/diffusion.pt"
    )

    started = time.time()
    running_loss = 0.0
    loader_iter = iter(train_loader)
    for step in range(start_step + 1, steps + 1):
        try:
            images, _ = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            images, _ = next(loader_iter)

        images = images.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            loss = model.training_loss(images)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        if log_every and step % log_every == 0:
            average = running_loss / min(log_every, step)
            print(f"step {step}/{steps} loss {average:.4f}")
            running_loss = 0.0

        if step % save_every == 0 or step == steps:
            save_checkpoint(
                checkpoint_path,
                model=model,
                config=config,
                optimizer=optimizer,
                step=step,
                model_name=str(get(config, "model.arch", "small_unet")),
                extra={"loss": loss.item()},
            )
            print(f"  saved checkpoint -> {resolve(checkpoint_path)}")

    print(f"done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
