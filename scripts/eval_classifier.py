#!/usr/bin/env python3
"""Evaluate a trained classifier on a split, for any supported architecture.

The architecture and image configuration are read from the checkpoint, so the
same script works for the small CNN and the ResNet18.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcf.classifiers import build_classifier  # noqa: E402
from medcf.data import build_dataloaders  # noqa: E402
from medcf.utils.checkpoint import load_checkpoint  # noqa: E402
from medcf.utils.config import deep_merge  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default="checkpoints/classifier_main.pt")
    parser.add_argument("--split", default="test", choices=["train", "validation", "test"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=None)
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

    if args.smoke:
        config = deep_merge(
            config,
            {"data": {"batch_size": 4, "num_workers": 0, "cache": False}},
        )
    max_batches = 1 if args.smoke else args.max_batches

    loaders = build_dataloaders(config, splits=(args.split,))
    loader = loaders[args.split]

    model = build_classifier(config).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    classes = list(config.get("data", {}).get("classes", []))
    predictions: list[int] = []
    targets: list[int] = []

    with torch.no_grad():
        for batch_index, (images, labels) in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device, non_blocking=True)
            logits = model(images)
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    if not targets:
        raise RuntimeError("no samples were evaluated")

    label_ids = list(range(len(classes)))
    accuracy = accuracy_score(targets, predictions)
    balanced = balanced_accuracy_score(targets, predictions)
    macro_f1 = f1_score(
        targets, predictions, average="macro", labels=label_ids, zero_division=0
    )

    print(f"checkpoint: {Path(args.checkpoint).resolve()}")
    print(f"split: {args.split}  images: {len(targets)}")
    print(f"accuracy: {accuracy * 100:.2f}%")
    print(f"balanced accuracy: {balanced * 100:.2f}%")
    print(f"macro F1: {macro_f1:.4f}")
    print("\nclassification report:")
    print(
        classification_report(
            targets,
            predictions,
            labels=label_ids,
            target_names=classes,
            zero_division=0,
        )
    )
    print("confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(targets, predictions, labels=label_ids))


if __name__ == "__main__":
    main()
