"""
City-level hold-out splitter for the urban-morphology dataset.

Why this exists
---------------
`split_dataset.py` does a random tile-level shuffle within each class. That
puts tiles from the same city into both train AND test, so the model can
"remember" city-specific colours, vegetation, lighting, etc. instead of
learning the underlying morphology pattern. The reported test accuracy
therefore overstates how well the model generalises to a brand-new city.

This script fixes that:
  * `held_out_cities` (per class) are removed from train/val entirely and
    placed in `test_unseen/` — those cities are what the model has never
    seen during training.
  * The remaining cities are then tile-randomly split 70/15/15 into
    `train/`, `val/`, `test_seen/` (a same-city test set kept for
    backwards comparison with the old protocol).

Run order
---------
    python scripts/split_by_city.py            # uses defaults
    python scripts/split_by_city.py --train 0.75 --val 0.10
    python scripts/split_by_city.py --hold grid:melbourne organic:tokyo radial:paris

After this, RETRAIN the three models (re-run the model_training_*.ipynb
notebooks). They read from `dataset/train` and `dataset/val` automatically,
so no notebook changes are required.

Then run `models/evaluation_unseen.ipynb` to get the true unseen-city
generalisation numbers.
"""

import argparse
import random
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

LABELS = ["grid", "radial", "organic"]
SPLITS = ["train", "val", "test_seen", "test_unseen"]

# Default cities to hold out per class. Picked because they have enough tiles
# to give a meaningful per-city accuracy number and are visually distinctive.
DEFAULT_HOLD_OUT = {
    "grid":    ["melbourne", "phoenix"],
    "organic": ["tokyo", "rio"],
    "radial":  ["paris", "tehran"],
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset_dir", default="dataset",
                   help="Root dataset folder (default: dataset)")
    p.add_argument("--train", type=float, default=0.70,
                   help="Train fraction of the SEEN-city tiles (default 0.70)")
    p.add_argument("--val", type=float, default=0.15,
                   help="Val fraction of the SEEN-city tiles (default 0.15)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--hold", nargs="*", default=None,
        help="Override held-out cities. Format: class:city. "
             "Repeat for multiple. Example: --hold grid:melbourne organic:tokyo",
    )
    return p.parse_args()


# ──────────────────────────── helpers ────────────────────────────────────────

CITY_RE = re.compile(r"^([a-z_]+?)(?:_grid)?_tile_\d+", re.IGNORECASE)


def city_from_filename(stem: str) -> str:
    """Recover the city name from a tile filename.

    Examples
    --------
        chicago_tile_44.png       -> chicago
        beijing_grid_tile_42.png  -> beijing
        sao_paulo_tile_3.png      -> sao_paulo  (handles underscores)
    """
    m = CITY_RE.match(stem)
    if not m:
        # fall back: take everything before the last "_tile_..."
        if "_tile_" in stem:
            return stem.rsplit("_tile_", 1)[0].replace("_grid", "")
        return stem
    return m.group(1).lower()


def parse_hold_arg(items):
    if not items:
        return DEFAULT_HOLD_OUT
    out = defaultdict(list)
    for it in items:
        if ":" not in it:
            raise ValueError(f"--hold entry must be class:city, got {it!r}")
        cls, city = it.split(":", 1)
        cls = cls.strip().lower()
        city = city.strip().lower()
        if cls not in LABELS:
            raise ValueError(f"Unknown class {cls!r} in --hold (must be one of {LABELS})")
        out[cls].append(city)
    # ensure every class has SOMETHING held out so test_unseen isn't empty
    for cls in LABELS:
        if cls not in out:
            out[cls] = DEFAULT_HOLD_OUT[cls]
    return dict(out)


def collect_all_pngs(dataset_dir: Path):
    """Sweep every existing split folder so we can re-split cleanly."""
    all_tiles = defaultdict(list)
    seen_in = ["train", "val", "test", "test_seen", "test_unseen"]
    for split in seen_in:
        for label in LABELS:
            folder = dataset_dir / split / label
            if not folder.exists():
                continue
            pngs = list(folder.glob("*.png")) + list(folder.glob("*.PNG"))
            all_tiles[label].extend(pngs)
            if pngs:
                print(f"  found {len(pngs):>4d} PNGs in {split}/{label}")
    return all_tiles


def stage_to_temp(all_tiles, staging_root: Path):
    """Move every collected PNG into a flat staging area keyed by class.

    Source folders overlap with destination split folders (train/, val/,
    test/), so we have to relocate the source files BEFORE clearing the
    output dirs — otherwise we'd delete the very files we want to copy.
    """
    staged = defaultdict(list)
    for label, paths in all_tiles.items():
        (staging_root / label).mkdir(parents=True, exist_ok=True)
        for p in paths:
            target = staging_root / label / p.name
            if target.exists():
                target = staging_root / label / f"{p.stem}_{random.randint(1000, 9999)}.png"
            shutil.move(str(p), str(target))
            staged[label].append(target)
    return staged


def make_output_dirs(dataset_dir: Path):
    for split in SPLITS:
        for label in LABELS:
            (dataset_dir / split / label).mkdir(parents=True, exist_ok=True)


def clear_split_folders(dataset_dir: Path):
    for split in SPLITS:
        for label in LABELS:
            folder = dataset_dir / split / label
            if folder.exists():
                for f in list(folder.glob("*.png")) + list(folder.glob("*.PNG")):
                    f.unlink()


def remove_legacy_test_folder(dataset_dir: Path):
    """Old workflow used `test/`; new workflow uses test_seen/ + test_unseen/.
    If the old folder still exists after we copy everything out, prune its PNGs
    so it doesn't confuse later scripts."""
    legacy = dataset_dir / "test"
    if not legacy.exists():
        return
    for label in LABELS:
        folder = legacy / label
        if folder.exists():
            for f in list(folder.glob("*.png")) + list(folder.glob("*.PNG")):
                f.unlink()


# ──────────────────────────── core split ─────────────────────────────────────

def split_and_copy(all_tiles, dataset_dir: Path, hold_map,
                   train_ratio, val_ratio, seed):
    random.seed(seed)
    test_ratio = round(1.0 - train_ratio - val_ratio, 6)
    print(f"\nSeen-city split → train={train_ratio} val={val_ratio} test_seen={test_ratio}")
    print("Held-out cities (go to test_unseen):")
    for cls in LABELS:
        print(f"  {cls:<8}: {', '.join(hold_map[cls])}")
    print()

    stats = defaultdict(lambda: defaultdict(int))
    cities_per_split = defaultdict(lambda: defaultdict(set))

    for label, paths in all_tiles.items():
        held = set(c.lower() for c in hold_map.get(label, []))

        unseen_paths, seen_paths = [], []
        for p in paths:
            city = city_from_filename(p.stem).lower()
            (unseen_paths if city in held else seen_paths).append((city, p))

        # warn if held-out cities have no tiles
        present_held = {c for c, _ in unseen_paths}
        for c in held:
            if c not in present_held:
                print(f"  warning: held-out city '{c}' for class '{label}' "
                      f"has 0 tiles — check the spelling against your filenames")

        # tile-level random split of the SEEN cities
        random.shuffle(seen_paths)
        n = len(seen_paths)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)

        plan = {
            "train":     seen_paths[:n_train],
            "val":       seen_paths[n_train:n_train + n_val],
            "test_seen": seen_paths[n_train + n_val:],
            "test_unseen": unseen_paths,
        }

        for split_name, items in plan.items():
            dest = dataset_dir / split_name / label
            for city, src in items:
                dst = dest / src.name
                if dst.exists():
                    dst = dest / f"{src.stem}_{random.randint(1000, 9999)}.png"
                shutil.copy2(src, dst)
                stats[split_name][label] += 1
                cities_per_split[split_name][label].add(city)

    # ── summary table ──────────────────────────────────────────────────────
    print(f"\n{'split':<14}{'grid':>8}{'radial':>8}{'organic':>8}{'total':>8}")
    print("-" * 50)
    for split in SPLITS:
        row = {lbl: stats[split][lbl] for lbl in LABELS}
        total = sum(row.values())
        print(f"  {split:<12}{row['grid']:>8}{row['radial']:>8}{row['organic']:>8}{total:>8}")

    print("\nCities per split (sanity check — train and test_unseen MUST NOT overlap):")
    for split in SPLITS:
        print(f"  {split}:")
        for lbl in LABELS:
            cities = sorted(cities_per_split[split][lbl])
            print(f"    {lbl:<8}: {', '.join(cities) if cities else '(none)'}")

    # ── leakage check ──────────────────────────────────────────────────────
    leaks = []
    for lbl in LABELS:
        train_set  = cities_per_split["train"][lbl]
        unseen_set = cities_per_split["test_unseen"][lbl]
        bad = train_set & unseen_set
        if bad:
            leaks.append((lbl, sorted(bad)))
    if leaks:
        print("\nFAIL: city overlap between train and test_unseen:")
        for lbl, bad in leaks:
            print(f"  {lbl}: {bad}")
        raise SystemExit(1)
    print("\nOK: train and test_unseen share no cities.")
    print("\nDone. Now re-run the three model_training_*.ipynb notebooks,")
    print("then run models/evaluation_unseen.ipynb.")


def main():
    args = parse_args()
    if args.train + args.val >= 1.0:
        raise ValueError("--train + --val must be < 1.0 to leave a test_seen split")

    hold_map = parse_hold_arg(args.hold)
    dataset_dir = Path(args.dataset_dir).resolve()
    print(f"Dataset root: {dataset_dir}\n")

    print("Scanning existing split folders...")
    all_tiles = collect_all_pngs(dataset_dir)
    total = sum(len(v) for v in all_tiles.values())
    if total == 0:
        raise FileNotFoundError(
            f"No PNG tiles found under {dataset_dir}/. "
            "Expected dataset/{train,val,test}/{grid,radial,organic}/*.png"
        )
    print(f"Total tiles found: {total}")

    # Move sources to a sibling staging dir so we can safely wipe + repopulate
    # the split folders without losing data.
    random.seed(args.seed)
    with tempfile.TemporaryDirectory(prefix="umml_stage_", dir=dataset_dir.parent) as tmp:
        staging_root = Path(tmp)
        print(f"\nStaging tiles in {staging_root} ...")
        staged = stage_to_temp(all_tiles, staging_root)

        make_output_dirs(dataset_dir)
        clear_split_folders(dataset_dir)
        split_and_copy(staged, dataset_dir, hold_map,
                       args.train, args.val, args.seed)
    remove_legacy_test_folder(dataset_dir)


if __name__ == "__main__":
    main()
