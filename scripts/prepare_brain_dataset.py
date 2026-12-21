from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


def prepare_brain(source_dir: Path, output_dir: Path, val_split: float = 0.15, seed: int = 42) -> None:
    random.seed(seed)

    train_src = source_dir / "Training"
    test_src = source_dir / "Testing"

    if not train_src.exists() or not test_src.exists():
        raise FileNotFoundError(f"Expected 'Training' and 'Testing' folders inside {source_dir}")

    # Discover classes programmatically from Training folder
    class_dirs = [d for d in train_src.iterdir() if d.is_dir()]
    class_names = sorted([d.name for d in class_dirs])

    print(f"Discovered {len(class_names)} Brain Tumor classes:")
    for c in class_names:
        print(f"  - {c}")

    stats = {split: {c: 0 for c in class_names} for split in ["train", "val", "test"]}

    for c in class_names:
        train_class_src = train_src / c
        test_class_src = test_src / c

        # Get all image files in Training
        train_files = sorted([f for f in train_class_src.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        random.shuffle(train_files)

        n_val = int(len(train_files) * val_split)
        val_files = train_files[:n_val]
        actual_train_files = train_files[n_val:]

        # Testing files
        test_files = sorted([f for f in test_class_src.iterdir() if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}])

        # Destination dirs
        dst_train = output_dir / "train" / c
        dst_val = output_dir / "val" / c
        dst_test = output_dir / "test" / c

        dst_train.mkdir(parents=True, exist_ok=True)
        dst_val.mkdir(parents=True, exist_ok=True)
        dst_test.mkdir(parents=True, exist_ok=True)

        for f in actual_train_files:
            shutil.copy2(f, dst_train / f.name)
        stats["train"][c] = len(actual_train_files)

        for f in val_files:
            shutil.copy2(f, dst_val / f.name)
        stats["val"][c] = len(val_files)

        for f in test_files:
            shutil.copy2(f, dst_test / f.name)
        stats["test"][c] = len(test_files)

    print("\nBrain MRI dataset split complete. Per-class image counts:")
    for split in ["train", "val", "test"]:
        total_split = sum(stats[split].values())
        print(f"\n--- {split.upper()} (Total: {total_split}) ---")
        for c in class_names:
            print(f"  {c}: {stats[split][c]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Brain Tumor MRI dataset with train/val/test splits.")
    parser.add_argument("--source-dir", default="Brain dataset", help="Path to original Brain dataset directory")
    parser.add_argument("--output-dir", default="datasets/brain_images", help="Target output directory")
    parser.add_argument("--val-split", type=float, default=0.15, help="Fraction of train to carve into validation")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic split")
    args = parser.parse_args()

    prepare_brain(
        source_dir=Path(args.source_dir),
        output_dir=Path(args.output_dir),
        val_split=args.val_split,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
