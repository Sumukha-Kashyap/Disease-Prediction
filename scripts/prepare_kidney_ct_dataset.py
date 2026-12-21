from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def prepare_kidney_ct(
    source_dir: Path,
    output_dir: Path,
    train_split: float = 0.70,
    val_split: float = 0.15,
    seed: int = 42,
) -> None:
    random.seed(seed)

    # If nested directory exists, find the directory containing class folders
    base_dir = source_dir
    nested = source_dir / "CT-KIDNEY-DATASET-Normal-Cyst-Tumor-Stone"
    if nested.exists() and nested.is_dir():
        base_dir = nested

    class_dirs = [d for d in base_dir.iterdir() if d.is_dir()]
    class_names = sorted([d.name for d in class_dirs])

    print(f"Discovered {len(class_names)} Kidney CT classes in {base_dir}:")
    for c in class_names:
        print(f"  - {c}")

    stats = {split: {c: 0 for c in class_names} for split in ["train", "val", "test"]}

    for c in class_names:
        class_src = base_dir / c
        files = sorted([f for f in class_src.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        random.shuffle(files)

        n_total = len(files)
        n_train = int(n_total * train_split)
        n_val = int(n_total * val_split)

        train_files = files[:n_train]
        val_files = files[n_train : n_train + n_val]
        test_files = files[n_train + n_val :]

        dst_train = output_dir / "train" / c
        dst_val = output_dir / "val" / c
        dst_test = output_dir / "test" / c

        dst_train.mkdir(parents=True, exist_ok=True)
        dst_val.mkdir(parents=True, exist_ok=True)
        dst_test.mkdir(parents=True, exist_ok=True)

        for f in train_files:
            shutil.copy2(f, dst_train / f.name)
        stats["train"][c] = len(train_files)

        for f in val_files:
            shutil.copy2(f, dst_val / f.name)
        stats["val"][c] = len(val_files)

        for f in test_files:
            shutil.copy2(f, dst_test / f.name)
        stats["test"][c] = len(test_files)

    print("\nKidney CT dataset split complete. Per-class image counts:")
    for split in ["train", "val", "test"]:
        total_split = sum(stats[split].values())
        print(f"\n--- {split.upper()} (Total: {total_split}) ---")
        for c in class_names:
            print(f"  {c}: {stats[split][c]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Kidney CT dataset with 70/15/15 train/val/test splits.")
    parser.add_argument("--source-dir", default="Kidney dataset", help="Path to original Kidney dataset directory")
    parser.add_argument("--output-dir", default="datasets/kidney_ct_images", help="Target output directory")
    parser.add_argument("--train-split", type=float, default=0.70, help="Train split ratio")
    parser.add_argument("--val-split", type=float, default=0.15, help="Val split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    args = parser.parse_args()

    prepare_kidney_ct(
        source_dir=Path(args.source_dir),
        output_dir=Path(args.output_dir),
        train_split=args.train_split,
        val_split=args.val_split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
