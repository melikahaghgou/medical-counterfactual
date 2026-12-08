#!/usr/bin/env python3
"""Create lesion-level HAM10000 train/validation/test splits.

The default is a class-stratified lesion-level split so that rare classes
(``df``, ``vasc``) appear in every split. ``--no-stratified`` reproduces the
original unstratified behaviour.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medcf.data import (  # noqa: E402
    check_no_lesion_overlap,
    format_split_report,
    lesion_level_split,
    load_records,
    save_splits,
    split_report,
)
from medcf.paths import DATA_ROOT, OUTPUTS_DIR  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--test-frac", type=float, default=0.1)
    parser.add_argument(
        "--stratified",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stratify lesions by class (default: true)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="write to outputs/smoke/splits instead of overwriting the data splits",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = args.metadata or (args.data_root / "raw" / "HAM10000_metadata.csv")
    out_dir = args.out_dir or (
        OUTPUTS_DIR / "smoke" / "splits" if args.smoke else args.data_root
    )

    records = load_records(metadata)
    splits = lesion_level_split(
        records,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        seed=args.seed,
        stratify=args.stratified,
    )
    report = split_report(splits)
    overlaps = check_no_lesion_overlap(splits)
    written = save_splits(splits, out_dir)

    print(f"metadata: {metadata}")
    print(f"stratified: {args.stratified}  seed: {args.seed}")
    print(format_split_report(report))
    print("\nlesion overlap (must all be 0):")
    for (left, right), count in overlaps.items():
        print(f"  {left} & {right}: {count}")
    print("\nwrote:")
    for split, path in written.items():
        print(f"  {split}: {path}")


if __name__ == "__main__":
    main()
