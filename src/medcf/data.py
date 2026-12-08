"""HAM10000 data pipeline.

Design notes
------------
* Splits are made at the *lesion* level, never the image level. HAM10000 has
  multiple images per lesion and splitting images would leak near-duplicates
  across train/validation/test.
* Training augmentation is restricted to flips and multiples of 90 degree
  rotations. Dermoscopy colour carries diagnostic signal, so no colour jitter,
  brightness or arbitrary-angle rotations are used.
* Images are returned in the diffusion models' space: ``float32`` tensors in
  ``[-1, 1]`` at the configured square resolution.
* Importing this module has no side effects; splits are read or built only when
  a function is called.
"""

from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from medcf import CLASSES
from medcf.paths import DATA_ROOT, resolve

SPLIT_FILES = {
    "train": "train.csv",
    "validation": "validation.csv",
    "val": "validation.csv",
    "test": "test.csv",
}

_IMAGE_TRANSPOSE = {
    0: None,
    1: Image.Transpose.ROTATE_90,
    2: Image.Transpose.ROTATE_180,
    3: Image.Transpose.ROTATE_270,
}


def load_records(csv_path: str | Path) -> list[dict[str, str]]:
    """Read a HAM10000 metadata/split CSV into a list of row dictionaries."""
    path = resolve(csv_path)
    with open(path, "r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_split(
    data_root: str | Path = DATA_ROOT,
    split: str = "train",
) -> list[dict[str, str]]:
    """Load one named split (``train``, ``validation``/``val`` or ``test``)."""
    try:
        filename = SPLIT_FILES[split]
    except KeyError as exc:
        raise ValueError(f"unknown split {split!r}") from exc
    return load_records(Path(data_root) / filename)


def load_all_splits(
    data_root: str | Path = DATA_ROOT,
) -> dict[str, list[dict[str, str]]]:
    """Load the three canonical splits keyed by ``train``/``validation``/``test``."""
    return {
        name: load_split(data_root, name)
        for name in ("train", "validation", "test")
    }


def class_counts(
    records: Sequence[dict[str, str]],
    classes: Sequence[str] = CLASSES,
) -> dict[str, int]:
    """Count images per class, including zero-count classes."""
    counts = Counter(record["dx"] for record in records)
    return {name: int(counts.get(name, 0)) for name in classes}


def lesion_counts(records: Sequence[dict[str, str]]) -> int:
    """Number of distinct lesions represented by ``records``."""
    return len({record["lesion_id"] for record in records})


def _allocate_split_sizes(
    n: int,
    val_frac: float,
    test_frac: float,
) -> tuple[int, int, int]:
    """Return ``(n_train, n_val, n_test)`` for ``n`` lesions of one class."""
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    if n >= 3:
        n_test = max(1, n_test)
        n_val = max(1, n_val)
    while n - n_test - n_val < 1:
        if n_test >= n_val and n_test > 1:
            n_test -= 1
        elif n_val > 1:
            n_val -= 1
        else:
            break
    return n - n_test - n_val, n_val, n_test


def lesion_level_split(
    records: Sequence[dict[str, str]],
    *,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
    stratify: bool = True,
) -> dict[str, list[dict[str, str]]]:
    """Split ``records`` by lesion, optionally stratified by lesion class.

    A lesion's class is the majority ``dx`` among its images. Stratification is
    recommended because ``df`` and ``vasc`` are rare; without it a split can end
    up with no examples of a class.
    """
    if not 0.0 <= val_frac < 1.0 or not 0.0 <= test_frac < 1.0:
        raise ValueError("val_frac and test_frac must be in [0, 1)")
    if val_frac + test_frac >= 1.0:
        raise ValueError("val_frac + test_frac must be < 1")

    by_lesion: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        by_lesion[record["lesion_id"]].append(record)

    lesion_class = {
        lesion_id: Counter(row["dx"] for row in rows).most_common(1)[0][0]
        for lesion_id, rows in by_lesion.items()
    }

    groups: dict[str, list[str]] = defaultdict(list)
    if stratify:
        for lesion_id, label in lesion_class.items():
            groups[label].append(lesion_id)
    else:
        groups["_all"] = list(by_lesion)

    rng = random.Random(seed)
    assigned: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for label in sorted(groups):
        lesion_ids = sorted(groups[label])
        rng.shuffle(lesion_ids)
        n_train, n_val, n_test = _allocate_split_sizes(
            len(lesion_ids), val_frac, test_frac
        )
        assigned["train"].update(lesion_ids[:n_train])
        assigned["validation"].update(lesion_ids[n_train : n_train + n_val])
        assigned["test"].update(lesion_ids[n_train + n_val : n_train + n_val + n_test])

    return {
        split: [record for record in records if record["lesion_id"] in ids]
        for split, ids in assigned.items()
    }


def save_splits(
    splits: dict[str, list[dict[str, str]]],
    out_dir: str | Path = DATA_ROOT,
) -> dict[str, Path]:
    """Write each split to ``{out_dir}/{split}.csv`` and return the paths."""
    out_dir = resolve(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split, records in splits.items():
        if not records:
            continue
        path = out_dir / f"{split}.csv"
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        written[split] = path
    return written


def split_report(
    splits: dict[str, list[dict[str, str]]],
    classes: Sequence[str] = CLASSES,
) -> dict[str, dict[str, Any]]:
    """Return per-split image counts, lesion counts and per-class counts."""
    return {
        split: {
            "images": len(records),
            "lesions": lesion_counts(records),
            "per_class": class_counts(records, classes),
        }
        for split, records in splits.items()
    }


def format_split_report(
    report: dict[str, dict[str, Any]],
    classes: Sequence[str] = CLASSES,
) -> str:
    """Render :func:`split_report` as a plain-text table."""
    header = f"{'split':<12}{'images':>8}{'lesions':>9}  " + "  ".join(
        f"{name:>6}" for name in classes
    )
    lines = [header, "-" * len(header)]
    for split, info in report.items():
        counts = "  ".join(f"{info['per_class'][name]:>6}" for name in classes)
        lines.append(
            f"{split:<12}{info['images']:>8}{info['lesions']:>9}  {counts}"
        )
    return "\n".join(lines)


def check_no_lesion_overlap(
    splits: dict[str, list[dict[str, str]]],
) -> dict[tuple[str, str], int]:
    """Return pairwise lesion-overlap counts (all should be zero)."""
    lesion_sets = {
        split: {record["lesion_id"] for record in records}
        for split, records in splits.items()
    }
    overlaps: dict[tuple[str, str], int] = {}
    names = sorted(lesion_sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlaps[(left, right)] = len(lesion_sets[left] & lesion_sets[right])
    return overlaps


class RandomRightAngleRotation:
    """Rotate a PIL image by a random multiple of 90 degrees."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def __call__(self, image: Image.Image) -> Image.Image:
        if random.random() >= self.p:
            return image
        transpose = _IMAGE_TRANSPOSE[random.randint(0, 3)]
        return image if transpose is None else image.transpose(transpose)


class HAM10000Dataset(Dataset):
    """Image/label dataset over a list of HAM10000 CSV records.

    Parameters
    ----------
    records:
        Rows from a split CSV.
    images_dir:
        Directory containing ``{image_id}.jpg`` files.
    classes:
        Ordered class names; the index in this sequence is the label.
    image_size:
        Square output resolution.
    train:
        Enables augmentation when true.
    augment:
        Whether to apply flips/90-degree rotations (only used in train mode).
    cache:
        Keep resized images in memory (as ``uint8`` arrays) after first access.
    """

    def __init__(
        self,
        records: Sequence[dict[str, str]],
        images_dir: str | Path,
        classes: Sequence[str] = CLASSES,
        image_size: int = 64,
        train: bool = False,
        augment: bool = True,
        cache: bool = False,
    ) -> None:
        self.records = list(records)
        self.images_dir = resolve(images_dir)
        self.classes = list(classes)
        self.class_to_idx = {name: index for index, name in enumerate(self.classes)}
        self.image_size = int(image_size)
        self.train = train
        self.augment = augment and train
        self.cache = cache
        self._cache: dict[int, np.ndarray] = {}

        self._resize = transforms.Resize(
            (self.image_size, self.image_size),
            interpolation=transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )
        self._augment = transforms.Compose(
            [
                RandomRightAngleRotation(p=0.5),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ]
        )
        self._to_tensor = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def _load_resized(self, index: int) -> Image.Image:
        if self.cache and index in self._cache:
            return Image.fromarray(self._cache[index])

        record = self.records[index]
        path = self.images_dir / f"{record['image_id']}.jpg"
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        image = self._resize(image)

        if self.cache:
            self._cache[index] = np.asarray(image, dtype=np.uint8)
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image = self._load_resized(index)
        if self.augment:
            image = self._augment(image)
        tensor = self._to_tensor(image)
        label = self.class_to_idx[self.records[index]["dx"]]
        return tensor, label


def build_loader(
    records: Sequence[dict[str, str]],
    *,
    data_root: str | Path = DATA_ROOT,
    classes: Sequence[str] = CLASSES,
    image_size: int = 64,
    train: bool = False,
    augment: bool = True,
    cache: bool = False,
    batch_size: int = 32,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Build a ``DataLoader`` over ``records`` with the project's transforms."""
    dataset = HAM10000Dataset(
        records,
        images_dir=Path(data_root) / "raw" / "images",
        classes=classes,
        image_size=image_size,
        train=train,
        augment=augment,
        cache=cache,
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        generator=generator if train else None,
        persistent_workers=num_workers > 0,
    )


def build_dataloaders(
    config: dict[str, Any],
    *,
    splits: Iterable[str] = ("train", "validation", "test"),
    seed: int | None = None,
) -> dict[str, DataLoader]:
    """Build loaders for the requested splits from a resolved config."""
    data_cfg = config.get("data", {})
    data_root = resolve(data_cfg.get("root", DATA_ROOT))
    classes = tuple(data_cfg.get("classes", CLASSES))
    image_size = int(data_cfg.get("image_size", 64))
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", True))
    augment = bool(data_cfg.get("augment", True))
    cache = bool(data_cfg.get("cache", False))
    run_seed = int(seed if seed is not None else config.get("seed", 42))

    records = {name: load_split(data_root, name) for name in splits}
    loaders: dict[str, DataLoader] = {}
    for name, rows in records.items():
        loaders[name] = build_loader(
            rows,
            data_root=data_root,
            classes=classes,
            image_size=image_size,
            train=(name == "train"),
            augment=augment,
            cache=cache,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            seed=run_seed,
        )
    return loaders


__all__ = [
    "SPLIT_FILES",
    "HAM10000Dataset",
    "RandomRightAngleRotation",
    "build_dataloaders",
    "build_loader",
    "check_no_lesion_overlap",
    "class_counts",
    "format_split_report",
    "lesion_counts",
    "lesion_level_split",
    "load_all_splits",
    "load_records",
    "load_split",
    "save_splits",
    "split_report",
]
