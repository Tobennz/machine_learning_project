"""
tile_single.py  —  cut one GeoTIFF into 256x256 PNG tiles
 
Skips bad tiles based on thresholds tuned per city type:
  - Nodata       : >50% pixels near-black (brightness < 5)
  - Water/ocean  : dark overall + blue channel dominant
  - Vegetation   : dark green pixels dominant
  - Dark terrain : >X% pixels dark (tuned per city preset)
 
City presets:
  default   — original Barcelona thresholds
  european  — relaxed for dense brick cities (Amsterdam, Paris, London)
              dark rooftops + canals won't false-positive as "dark terrain"
  tropical  — relaxed vegetation threshold for cities with heavy greenery
  arid      — relaxed for desert/bare-earth cities (Dubai, Cairo)
 
USAGE
    python3 scripts/tile_single.py \
        --input  data/raw/amsterdam.tif \
        --output dataset/train/radial \
        --prefix amsterdam \
        --city   european
 
    python3 scripts/tile_single.py \
        --input  data/raw/barcelona.tif \
        --output dataset/train/grid \
        --prefix barcelona
        # (--city defaults to 'default')
 
REQUIREMENTS
    pip install rasterio numpy Pillow
"""
 
import argparse
import numpy as np
from pathlib import Path
 
try:
    import rasterio
    from rasterio.windows import Window
except ImportError:
    raise SystemExit("Run: pip install rasterio")
try:
    from PIL import Image
except ImportError:
    raise SystemExit("Run: pip install Pillow")
 
TILE_SIZE = 256
 
# ── City preset thresholds ────────────────────────────────────────────────────
# Each preset: (NODATA, DARK, VEG, WATER_MEAN_MAX, WATER_BLUE_RATIO)
#
# DARK_THRESHOLD    — skip if >X% pixels have brightness < 90
#                     Amsterdam: dark brick rooftops + canal shadows push this
#                     high, so we raise the bar to 0.92 before skipping
# VEG_THRESHOLD     — skip if >X% pixels are dark-green vegetation
# WATER_MEAN_MAX    — tiles with mean brightness below this may be water
# WATER_BLUE_RATIO  — water: blue channel > red * this ratio
#
CITY_PRESETS = {
    "default": {
        "NODATA_THRESHOLD" : 0.50,
        "DARK_THRESHOLD"   : 0.70,   # original Barcelona value
        "VEG_THRESHOLD"    : 0.65,
        "WATER_MEAN_MAX"   : 60.0,
        "WATER_BLUE_RATIO" : 1.20,
    },
    "european": {
        # Dense European cities (Amsterdam, Paris, London, Berlin)
        # Dark terracotta/slate rooftops + urban canals trigger false positives
        # at the default 0.70 level → raise to 0.92 so only truly black tiles skip
        "NODATA_THRESHOLD" : 0.50,
        "DARK_THRESHOLD"   : 0.92,   # ← key change: almost all-black to skip
        "VEG_THRESHOLD"    : 0.75,   # parks are real urban fabric, keep them
        "WATER_MEAN_MAX"   : 40.0,   # canals are narrow — lower bar for water skip
        "WATER_BLUE_RATIO" : 1.30,   # canals appear more grey-green, not pure blue
    },
    "tropical": {
        # Cities with heavy tree canopy (Nairobi, São Paulo, Singapore)
        "NODATA_THRESHOLD" : 0.50,
        "DARK_THRESHOLD"   : 0.85,
        "VEG_THRESHOLD"    : 0.80,   # vegetation IS the city context, keep more
        "WATER_MEAN_MAX"   : 50.0,
        "WATER_BLUE_RATIO" : 1.25,
    },
    "arid": {
        # Desert/bare-earth cities (Dubai, Cairo, Riyadh)
        # Sandy terrain is mid-brightness so dark filter doesn't trigger much,
        # but keep water threshold strict for coastal tiles
        "NODATA_THRESHOLD" : 0.50,
        "DARK_THRESHOLD"   : 0.75,
        "VEG_THRESHOLD"    : 0.60,
        "WATER_MEAN_MAX"   : 55.0,
        "WATER_BLUE_RATIO" : 1.15,
    },
}
 
 
def parse_args():
    p = argparse.ArgumentParser(
        description="Tile a GeoTIFF into 256x256 urban PNGs."
    )
    p.add_argument("--input",  required=True, help="Path to input GeoTIFF")
    p.add_argument("--output", required=True, help="Folder to save PNG tiles")
    p.add_argument("--prefix", required=True, help="Filename prefix e.g. 'amsterdam'")
    p.add_argument(
        "--city",
        default="default",
        choices=list(CITY_PRESETS.keys()),
        help="Threshold preset: default | european | tropical | arid  (default: 'default')"
    )
    return p.parse_args()
 
 
def classify_tile(r, g, b, cfg):
    """
    Returns (keep: bool, reason: str).
    r, g, b are float arrays of shape (TILE_SIZE, TILE_SIZE).
    cfg is the threshold dict from CITY_PRESETS.
    """
    brightness = (r + g + b) / 3.0
    total      = float(TILE_SIZE * TILE_SIZE)
 
    # ── 1. nodata ──────────────────────────────────────────────────────────
    nodata_ratio = (brightness < 5).sum() / total
    if nodata_ratio > cfg["NODATA_THRESHOLD"]:
        return False, "nodata"
 
    # ── 2. water / ocean ───────────────────────────────────────────────────
    mean_all = brightness.mean()
    mean_r   = r.mean()
    mean_b   = b.mean()
    if mean_all < cfg["WATER_MEAN_MAX"] and mean_b > mean_r * cfg["WATER_BLUE_RATIO"]:
        return False, "water"
 
    # ── 3. vegetation (jungle / dense forest) ─────────────────────────────
    veg_mask  = (g > r * 1.12) & (g > b * 1.08) & (brightness < 140)
    veg_ratio = veg_mask.sum() / total
    if veg_ratio > cfg["VEG_THRESHOLD"]:
        return False, "vegetation"
 
    # ── 4. dark terrain (mountains, bare rock, shadows) ───────────────────
    dark_ratio = (brightness < 90).sum() / total
    if dark_ratio > cfg["DARK_THRESHOLD"]:
        return False, "dark terrain"
 
    return True, "ok"
 
 
def main():
    args    = parse_args()
    cfg     = CITY_PRESETS[args.city]
    src     = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
 
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")
 
    print(f"\n  Preset    : {args.city}")
    print(f"  Dark thresh: {cfg['DARK_THRESHOLD']}  |  "
          f"Veg thresh: {cfg['VEG_THRESHOLD']}  |  "
          f"Water mean max: {cfg['WATER_MEAN_MAX']}")
 
    with rasterio.open(src) as ds:
        W, H, nb = ds.width, ds.height, ds.count
        cols = W // TILE_SIZE
        rows = H // TILE_SIZE
        print(f"\n  {src.name}")
        print(f"  Size      : {W} x {H} px  ({nb} bands, {ds.dtypes[0]})")
        print(f"  Max tiles : {cols} x {rows} = {cols * rows}")
        print()
 
        saved   = 0
        skipped = {"nodata": 0, "water": 0, "vegetation": 0, "dark terrain": 0}
 
        for row in range(rows):
            for col in range(cols):
                win = Window(col * TILE_SIZE, row * TILE_SIZE, TILE_SIZE, TILE_SIZE)
 
                bands = []
                for b_idx in range(1, min(nb + 1, 4)):
                    raw = ds.read(b_idx, window=win).astype(np.float32)
                    if ds.dtypes[0] == 'uint16':
                        p2, p98 = np.percentile(raw[raw > 0], [2, 98]) if np.any(raw > 0) else (0, 1)
                        raw = np.clip((raw - p2) / (p98 - p2 + 1e-6), 0, 1) * 255
                    bands.append(raw)
 
                while len(bands) < 3:
                    bands.append(np.zeros((TILE_SIZE, TILE_SIZE), dtype=np.float32))
 
                r, g, b = bands[0], bands[1], bands[2]
 
                keep, reason = classify_tile(r, g, b, cfg)
 
                if not keep:
                    skipped[reason] = skipped.get(reason, 0) + 1
                    continue
 
                rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
                Image.fromarray(rgb).save(out_dir / f"{args.prefix}_tile_{saved}.png")
                saved += 1
 
    print(f"  Saved   : {saved} tiles  →  {out_dir}")
    print(f"  Skipped : ", end="")
    skipped_str = " | ".join(f"{v} {k}" for k, v in skipped.items() if v > 0)
    print(skipped_str if skipped_str else "none")
    print()
 
 
if __name__ == "__main__":
    main()