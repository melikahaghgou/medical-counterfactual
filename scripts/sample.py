#!/usr/bin/env python3
"""Sample images from a trained DDPM checkpoint and save a grid."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torchvision.utils import save_image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcf.diffusion import build_diffusion_model, ddim_sample  # noqa: E402
from medcf.paths import OUTPUTS_DIR, resolve  # noqa: E402
from medcf.utils.checkpoint import load_checkpoint  # noqa: E402
from medcf.utils.config import get  # noqa: E402
from medcf.utils.seed import seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default="checkpoints/diffusion_a.pt")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    config = checkpoint["config"]

    seed = int(args.seed if args.seed is not None else config.get("seed", 42))
    seed_everything(seed)

    model = build_diffusion_model(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    num_samples = 2 if args.smoke else args.num_samples
    steps = 5 if args.smoke else args.steps
    image_size = int(get(config, "data.image_size", 64))
    in_channels = int(get(config, "model.in_channels", 3))

    output = args.output or (
        OUTPUTS_DIR / "smoke" / "samples.png"
        if args.smoke
        else OUTPUTS_DIR / "samples" / f"{args.checkpoint.stem}.png"
    )

    samples = ddim_sample(
        model,
        model.schedule,
        shape=(num_samples, in_channels, image_size, image_size),
        device=device,
        num_steps=steps,
        eta=args.eta,
    )
    output = resolve(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        samples,
        output,
        normalize=True,
        value_range=(-1, 1),
        nrow=min(8, num_samples),
    )
    print(f"sampled {num_samples} images with {steps} DDIM steps")
    print(f"saved grid -> {output}")


if __name__ == "__main__":
    main()
