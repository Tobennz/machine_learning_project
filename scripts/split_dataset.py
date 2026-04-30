import os
import shutil
import random
import argparse
from pathlib import Path
from collections import defaultdict
 
LABELS = ["grid", "radial", "organic"]
SPLITS = ["train", "val", "test"]
 
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", default="dataset",  help="Root dataset folder")
    p.add_argument("--train",       type=float, default=0.70)
    p.add_argument("--val",         type=float, default=0.15)
    p.add_argument("--seed",        type=int,   default=42)
    return p.parse_args()
 
def collect_all_pngs(dataset_dir):
    """Gather every PNG across ALL existing splits so we can re-split cleanly."""
    dataset_dir = Path(dataset_dir)
    all_tiles = defaultdict(list)
 
    for split in SPLITS:
        for label in LABELS:
            folder = dataset_dir / split / label
            if not folder.exists():
                continue
            pngs = list(folder.glob("*.png")) + list(folder.glob("*.PNG"))
            all_tiles[label].extend(pngs)
            print(f"  Found {len(pngs):>4d} PNGs in {split}/{label}")
 
    return all_tiles
 
def make_output_dirs(dataset_dir):
    for split in SPLITS:
        for label in LABELS:
            (Path(dataset_dir) / split / label).mkdir(parents=True, exist_ok=True)
 
def clear_existing_splits(dataset_dir):
    """Remove all PNGs from existing split folders before re-copying."""
    for split in SPLITS:
        for label in LABELS:
            folder = Path(dataset_dir) / split / label
            if folder.exists():
                for f in folder.glob("*.png"):
                    f.unlink()
                for f in folder.glob("*.PNG"):
                    f.unlink()
 
def split_and_copy(all_tiles, dataset_dir, train_ratio, val_ratio, seed):
    dataset_dir = Path(dataset_dir)
    random.seed(seed)
    test_ratio = round(1.0 - train_ratio - val_ratio, 6)
 
    print(f"\nSplit ratios → train={train_ratio}  val={val_ratio}  test={test_ratio}\n")
 
    stats = defaultdict(lambda: defaultdict(int))
 
    for label, paths in all_tiles.items():
        random.shuffle(paths)
        n       = len(paths)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
 
        splits_map = {
            "train": paths[:n_train],
            "val":   paths[n_train : n_train + n_val],
            "test":  paths[n_train + n_val:],
        }
 
        for split_name, split_paths in splits_map.items():
            dest_dir = dataset_dir / split_name / label
            for src in split_paths:
                dst = dest_dir / src.name
                # handle rare name collisions
                if dst.exists():
                    dst = dest_dir / f"{src.stem}_{random.randint(1000,9999)}.png"
                shutil.copy2(src, dst)
                stats[split_name][label] += 1
 
    # ── summary table ──────────────────────────────────────────────────────
    print(f"{'':12s}{'grid':>8s}{'radial':>8s}{'organic':>8s}{'total':>8s}")
    print("─" * 50)
    for split in SPLITS:
        row   = {lbl: stats[split][lbl] for lbl in LABELS}
        total = sum(row.values())
        print(f"  {split:10s}{row['grid']:>8d}{row['radial']:>8d}{row['organic']:>8d}{total:>8d}")
 
    print("\n✓ Done — dataset/ is ready for model training.")
 
    # ── class balance warning ──────────────────────────────────────────────
    totals = {lbl: len(paths) for lbl, paths in all_tiles.items()}
    max_count = max(totals.values()) if totals else 1
    for lbl, cnt in totals.items():
        if cnt == 0:
            print(f"⚠️  WARNING: '{lbl}' has 0 tiles — collect more data for this class!")
        elif cnt < max_count * 0.5:
            print(f"⚠️  WARNING: '{lbl}' has only {cnt} tiles vs {max_count} max — classes are imbalanced.")
 
def main():
    args = parse_args()
 
    if args.train + args.val >= 1.0:
        raise ValueError("--train + --val must be less than 1.0 to leave room for test split")
 
    print(f"\nScanning {args.dataset_dir} for existing tiles...\n")
    all_tiles = collect_all_pngs(args.dataset_dir)
 
    total = sum(len(v) for v in all_tiles.values())
    if total == 0:
        raise FileNotFoundError(
            f"No PNG tiles found in {args.dataset_dir}/. "
            "Make sure your tiles are in dataset/train/grid, dataset/train/radial, dataset/train/organic"
        )
 
    print(f"\nTotal tiles found: {total}")
    make_output_dirs(args.dataset_dir)
    clear_existing_splits(args.dataset_dir)
    split_and_copy(all_tiles, args.dataset_dir, args.train, args.val, args.seed)
 
if __name__ == "__main__":
    main()