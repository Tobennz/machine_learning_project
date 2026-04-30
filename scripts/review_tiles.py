"""
review_tiles.py
---------------
Opens each tile image one by one and lets you keep or delete it.

USAGE
    python3 scripts/review_tiles.py --folder dataset/train/grid
    python3 scripts/review_tiles.py --folder dataset/train/radial
    python3 scripts/review_tiles.py --folder dataset/train/organic

CONTROLS
    K  or  ENTER  →  Keep tile
    D             →  Delete tile
    Q             →  Quit (saves progress, you can re-run to continue)

REQUIREMENTS
    pip install Pillow
"""

import argparse
import os
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError:
    raise SystemExit("Run: pip install Pillow")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--folder", required=True, help="Folder of PNG tiles to review")
    p.add_argument("--prefix", default=None,
                   help="Only review tiles with this prefix e.g. 'houston'")
    return p.parse_args()


def main():
    args   = parse_args()
    folder = Path(args.folder)

    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    tiles = sorted(folder.glob("*.png"))
    if args.prefix:
        tiles = [t for t in tiles if t.name.startswith(args.prefix)]

    if not tiles:
        print(f"No PNG tiles found in {folder}")
        return

    print(f"\n  Found {len(tiles)} tiles in {folder}")
    if args.prefix:
        print(f"  Filtering by prefix: {args.prefix}")
    print()
    print("  Controls:")
    print("    K or ENTER  →  Keep")
    print("    D           →  Delete")
    print("    Q           →  Quit")
    print()

    kept    = 0
    deleted = 0
    skipped = 0

    for i, tile_path in enumerate(tiles, 1):
        print(f"  [{i}/{len(tiles)}]  {tile_path.name}")

        # open image in default viewer (Preview on Mac, default viewer on Windows/Linux)
        if sys.platform == "darwin":
            os.system(f'open "{tile_path}"')
        elif sys.platform == "win32":
            os.system(f'start "" "{tile_path}"')
        else:
            os.system(f'xdg-open "{tile_path}" &')

        while True:
            try:
                choice = input("  Keep / Delete / Quit  [K/D/Q]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n\n  Interrupted — progress saved up to this point.")
                break

            if choice in ("k", ""):
                kept += 1
                break
            elif choice == "d":
                tile_path.unlink()
                print(f"  ✗ Deleted")
                deleted += 1
                break
            elif choice == "q":
                print(f"\n  Quit early.")
                print(f"  Kept: {kept}  |  Deleted: {deleted}  |  Remaining: {len(tiles)-i}")
                return
            else:
                print("  Please press K (keep), D (delete), or Q (quit)")

    print()
    print(f"  Done!")
    print(f"  Kept   : {kept}")
    print(f"  Deleted: {deleted}")
    print(f"\n  Re-run split_dataset.py when finished reviewing all folders.\n")


if __name__ == "__main__":
    main()
