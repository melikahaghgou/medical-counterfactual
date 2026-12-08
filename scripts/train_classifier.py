#!/usr/bin/env python3
"""Train a diagnostic classifier on a lesion-level split.

The architecture is selected by the config (``model.arch``: ``cnn`` or
``resnet18``). Class weights are always computed from the training split, never
hard-coded, and the checkpoint stores the fully resolved config so evaluation
can rebuild the exact model.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcf.classifiers import build_classifier  # noqa: E402
from medcf.classifiers.training import (  # noqa: E402
    build_optimizer,
    compute_class_weights,
)
from medcf.data import build_dataloaders, load_split  # noqa: E402
from medcf.paths import OUTPUTS_DIR, resolve  # noqa: E402
from medcf.utils.checkpoint import save_checkpoint  # noqa: E402
from medcf.utils.config import deep_merge, get, load_config, save_config  # noqa: E402
from medcf.utils.seed import seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default="configs/classifier_cnn.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="one epoch over two batches, checkpoint written under outputs/smoke",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def apply_smoke_overrides(config: dict) -> dict:
    arch = get(config, "model.arch", "cnn")
    overrides = {
        "data": {"batch_size": 4, "num_workers": 0, "cache": False},
        "train": {
            "epochs": 1,
            "max_train_batches": 2,
            "max_val_batches": 1,
            "amp": True,
        },
        "output": {
            "checkpoint": str(OUTPUTS_DIR / "smoke" / f"classifier_{arch}.pt")
        },
    }
    if str(arch).lower() in {"resnet18", "resnet"}:
        overrides["model"] = {"pretrained": False}
    return deep_merge(config, overrides)


def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None,
    amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    batches = batch_index + 1 if total else 0
    return total_loss / max(batches, 1), 100.0 * correct / max(total, 1)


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
    amp = bool(get(config, "train.amp", True)) and device.type == "cuda"

    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    epochs = int(train_cfg.get("epochs", 10))
    max_train_batches = train_cfg.get("max_train_batches")
    max_val_batches = train_cfg.get("max_val_batches")
    grad_clip = float(train_cfg.get("grad_clip", 0.0))
    log_every = int(train_cfg.get("log_every", 100))

    loaders = build_dataloaders(config, splits=("train", "validation"), seed=seed)
    train_loader = loaders["train"]
    val_loader = loaders["validation"]

    data_root = resolve(data_cfg.get("root", "data/HAM10000"))
    classes = tuple(data_cfg.get("classes", ()))
    train_records = load_split(data_root, "train")

    model = build_classifier(config).to(device)
    if bool(get(config, "train.class_weighting", True)):
        weights = compute_class_weights(train_records, classes, device=device)
    else:
        weights = None
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=float(train_cfg.get("label_smoothing", 0.0)),
    )

    optimizer = build_optimizer(
        model,
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
        backbone_lr_scale=float(train_cfg.get("backbone_lr_scale", 1.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    checkpoint_path = args.checkpoint or get(
        config, "output.checkpoint", "checkpoints/classifier.pt"
    )
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        batch_index = -1
        for batch_index, (images, labels) in enumerate(train_loader):
            if max_train_batches is not None and batch_index >= max_train_batches:
                break
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
            if log_every and (batch_index + 1) % log_every == 0:
                print(
                    f"epoch {epoch} batch {batch_index + 1} "
                    f"loss {running_loss / (batch_index + 1):.4f}"
                )

        batches = batch_index + 1 if total else 0
        train_loss = running_loss / max(batches, 1)
        train_accuracy = 100.0 * correct / max(total, 1)
        val_loss, val_accuracy = evaluate(
            model, val_loader, criterion, device, max_val_batches, amp
        )

        print(
            f"epoch {epoch}/{epochs} | train loss {train_loss:.4f} "
            f"acc {train_accuracy:.2f}% | val loss {val_loss:.4f} "
            f"acc {val_accuracy:.2f}%"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            save_checkpoint(
                checkpoint_path,
                model=model,
                config=config,
                optimizer=optimizer,
                epoch=epoch,
                model_name=str(get(config, "model.arch", "cnn")),
                extra={
                    "class_weights": None if weights is None else weights.tolist(),
                    "best_val_loss": best_val_loss,
                    "best_val_accuracy": best_val_accuracy,
                },
            )
            print(f"  saved checkpoint -> {resolve(checkpoint_path)}")

    save_config(config, Path(checkpoint_path).with_suffix(".yaml"))
    print(
        f"done in {time.time() - started:.1f}s | best val loss "
        f"{best_val_loss:.4f} acc {best_val_accuracy:.2f}%"
    )


if __name__ == "__main__":
    main()
