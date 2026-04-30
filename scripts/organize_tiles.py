

import os
import sys
import shutil
import random
import argparse
import logging
from pathlib import Path
from collections import defaultdict
 
import numpy as np
 
try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds
except ImportError:
    sys.exit("Missing rasterio.  Run:  pip install rasterio")
 
try:
    import osmnx as ox
    from shapely.geometry import box
except ImportError:
    sys.exit("Missing osmnx / shapely.  Run:  pip install osmnx shapely")
 
try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kw: x          # fallback — no progress bar
 
# ──────────────────────────────────────────────────────────────────────────────
# LOGGING
# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
 
 
# ──────────────────────────────────────────────────────────────────────────────
# CLASSIFICATION LOGIC
# ──────────────────────────────────────────────────────────────────────────────
 
def get_street_network(bbox_wgs84, buffer_m=50):
    """
    Query OSM for the street network inside a WGS-84 bounding box.
    Returns an osmnx graph, or None if the area has too few streets.
    bbox_wgs84 = (west, south, east, north)  i.e. (minx, miny, maxx, maxy)
    """
    west, south, east, north = bbox_wgs84
    try:
        G = ox.graph_from_bbox(
            bbox=(north, south, east, west),   # osmnx order: N S E W
            network_type="drive",
            retain_all=False,
            simplify=True,
        )
        return G
    except Exception as e:
        log.debug(f"OSM query failed: {e}")
        return None
 
 
def bearing_histogram(G):
    """Return a numpy array of all edge bearings (0–180°, folded)."""
    bearings = []
    for u, v, data in G.edges(data=True):
        try:
            b = data.get("bearing", None)
            if b is None:
                # compute from node coordinates
                y1, x1 = G.nodes[u]["y"], G.nodes[u]["x"]
                y2, x2 = G.nodes[v]["y"], G.nodes[v]["x"]
                b = (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + 360) % 360
            bearings.append(b % 180)           # fold to 0–180
        except Exception:
            continue
    return np.array(bearings)
 
 
def intersection_degree_stats(G):
    """Return mean and std of intersection node degrees."""
    degrees = [d for _, d in G.degree() if d >= 3]   # real intersections only
    if not degrees:
        return 0.0, 0.0
    return float(np.mean(degrees)), float(np.std(degrees))
 
 
def classify_tile(G, min_streets=5):
    """
    Classify a street network graph as 'grid', 'radial', or 'organic'.
 
    Decision rules
    ──────────────
    GRID:    bearings cluster tightly around 0°/90° (or any consistent pair
             90° apart), AND most intersections are 4-way.
 
    RADIAL:  high variance in bearings (streets point in many directions),
             AND average intersection degree is relatively high (merging roads).
 
    ORGANIC: everything else — irregular geometry, no dominant orientation.
    """
    if G is None or G.number_of_edges() < min_streets:
        return "unknown"
 
    # ── add bearings if not present ──
    try:
        G = ox.bearing.add_edge_bearings(G)
    except Exception:
        pass
 
    bearings = bearing_histogram(G)
    if len(bearings) < min_streets:
        return "unknown"
 
    mean_deg, std_deg = intersection_degree_stats(G)
 
    # ── grid detection ─────────────────────────────────────────────────────
    # Build a 180-bin histogram and check whether ≥40 % of edges fall within
    # ±10° of two peaks that are ~90° apart.
    hist, bin_edges = np.histogram(bearings, bins=36, range=(0, 180))   # 5°/bin
    hist_norm = hist / hist.sum()
 
    # Find top-2 peaks
    peak_indices = np.argsort(hist_norm)[::-1][:2]
    peak_angles  = bin_edges[peak_indices] + 2.5           # bin centres
    peak_weight  = hist_norm[peak_indices].sum()
 
    angle_diff = abs(peak_angles[0] - peak_angles[1])
    # 90° apart (or 180-90=90 when folded)
    is_orthogonal = (75 <= angle_diff <= 105) or (75 <= (180 - angle_diff) <= 105)
    dominant_enough = peak_weight >= 0.40
 
    if is_orthogonal and dominant_enough and mean_deg >= 3.5:
        return "grid"
 
    # ── radial detection ───────────────────────────────────────────────────
    # Radial networks have: high bearing entropy (many directions),
    # high avg intersection degree, and moderate-to-high std in degrees.
    bearing_entropy = -np.sum(
        hist_norm[hist_norm > 0] * np.log(hist_norm[hist_norm > 0])
    )
    max_entropy = np.log(36)   # uniform distribution baseline
 
    high_entropy   = bearing_entropy / max_entropy >= 0.75
    high_degree    = mean_deg >= 3.8
    varied_degree  = std_deg >= 1.0
 
    if high_entropy and high_degree and varied_degree:
        return "radial"
 
    # ── organic fallback ───────────────────────────────────────────────────
    return "organic"
 
 
# ──────────────────────────────────────────────────────────────────────────────
# TILE PROCESSING
# ──────────────────────────────────────────────────────────────────────────────
 
def tile_bbox_wgs84(tile_path):
    """
    Open a GeoTIFF and return its bounding box in WGS-84 (EPSG:4326).
    Returns (west, south, east, north) or None on failure.
    """
    try:
        with rasterio.open(tile_path) as src:
            bounds = src.bounds
            crs    = src.crs
            if crs is None:
                log.warning(f"No CRS found in {tile_path.name} — skipping")
                return None
            if crs.to_epsg() != 4326:
                west, south, east, north = transform_bounds(
                    crs, CRS.from_epsg(4326),
                    bounds.left, bounds.bottom, bounds.right, bounds.top,
                )
            else:
                west, south, east, north = bounds.left, bounds.bottom, bounds.right, bounds.top
        return (west, south, east, north)
    except Exception as e:
        log.warning(f"Could not read {tile_path.name}: {e}")
        return None
 
 
def collect_tiles(tiles_dir):
    """Return all .tif / .tiff files under tiles_dir."""
    tiles_dir = Path(tiles_dir)
    tiles = list(tiles_dir.rglob("*.tif")) + list(tiles_dir.rglob("*.tiff"))
    log.info(f"Found {len(tiles)} GeoTIFF tiles in {tiles_dir}")
    return tiles
 
 
def classify_all_tiles(tiles, min_streets=5):
    """
    For every tile, fetch OSM data and classify it.
    Returns a dict  {label: [tile_path, ...]}
    """
    classified = defaultdict(list)
    skipped = 0
 
    for tile_path in tqdm(tiles, desc="Classifying tiles"):
        bbox = tile_bbox_wgs84(tile_path)
        if bbox is None:
            skipped += 1
            continue
 
        G = get_street_network(bbox)
        label = classify_tile(G, min_streets=min_streets)
 
        if label == "unknown":
            log.debug(f"  SKIP (too few streets): {tile_path.name}")
            skipped += 1
            continue
 
        classified[label].append(tile_path)
        log.debug(f"  {label:8s}  {tile_path.name}")
 
    log.info(
        f"Classification complete — "
        f"grid={len(classified['grid'])}, "
        f"radial={len(classified['radial'])}, "
        f"organic={len(classified['organic'])}, "
        f"skipped={skipped}"
    )
    return classified
 
 
# ──────────────────────────────────────────────────────────────────────────────
# DATASET SPLITTING + COPYING
# ──────────────────────────────────────────────────────────────────────────────
 
SPLITS = ["train", "val", "test"]
LABELS = ["grid", "radial", "organic"]
 
 
def make_output_dirs(output_dir):
    output_dir = Path(output_dir)
    for split in SPLITS:
        for label in LABELS:
            (output_dir / split / label).mkdir(parents=True, exist_ok=True)
    log.info(f"Output directory structure created at: {output_dir}")
 
 
def split_and_copy(classified, output_dir, train_ratio, val_ratio, seed=42):
    """
    For each class, shuffle tiles then split into train / val / test.
    Copies (does NOT move) tiles into the destination folders.
    """
    output_dir = Path(output_dir)
    random.seed(seed)
    stats = defaultdict(lambda: defaultdict(int))
 
    for label, paths in classified.items():
        random.shuffle(paths)
        n = len(paths)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
 
        splits_map = {
            "train": paths[:n_train],
            "val":   paths[n_train : n_train + n_val],
            "test":  paths[n_train + n_val :],
        }
 
        for split_name, split_paths in splits_map.items():
            dest_dir = output_dir / split_name / label
            for src in split_paths:
                dst = dest_dir / src.name
                # avoid overwriting if names collide
                if dst.exists():
                    stem = src.stem
                    suffix = src.suffix
                    dst = dest_dir / f"{stem}_{random.randint(1000,9999)}{suffix}"
                shutil.copy2(src, dst)
                stats[split_name][label] += 1
 
    # ── print summary table ──────────────────────────────────────────────
    header = f"\n{'':12s}{'grid':>8s}{'radial':>8s}{'organic':>8s}{'total':>8s}"
    log.info(header)
    log.info("─" * len(header))
    for split in SPLITS:
        row = {lbl: stats[split][lbl] for lbl in LABELS}
        total = sum(row.values())
        log.info(
            f"  {split:10s}{row['grid']:>8d}{row['radial']:>8d}"
            f"{row['organic']:>8d}{total:>8d}"
        )
 
 
# ──────────────────────────────────────────────────────────────────────────────
# CSV FALLBACK  (for PNG tiles without geospatial metadata)
# ──────────────────────────────────────────────────────────────────────────────
 
def load_city_csv(csv_path):
    """
    Load a CSV with columns: filename, city, lat, lon
    Returns a list of (path, bbox_wgs84) tuples.
    Used when tiles are plain PNGs without embedded CRS.
 
    CSV example:
        filename,city,lat,lon
        barcelona_tile_001.png,Barcelona,41.3951,2.1734
        tokyo_tile_042.png,Tokyo,35.6892,139.6917
    """
    import csv
    HALF_DEG = 0.0023   # ~256 px at ~10 m/px Sentinel-2 ≈ 0.0023°
    rows = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lat, lon = float(row["lat"]), float(row["lon"])
            bbox = (lon - HALF_DEG, lat - HALF_DEG, lon + HALF_DEG, lat + HALF_DEG)
            rows.append((Path(row["filename"]), bbox))
    return rows
 
 
# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
 
def parse_args():
    p = argparse.ArgumentParser(description="Classify & organize urban morphology tiles.")
    p.add_argument("--tiles_dir",   default="data/tiles",  help="Folder containing GeoTIFF tiles")
    p.add_argument("--output_dir",  default="dataset",     help="Root output folder")
    p.add_argument("--train",       type=float, default=0.70, help="Train split ratio (default 0.70)")
    p.add_argument("--val",         type=float, default=0.15, help="Val split ratio   (default 0.15)")
    p.add_argument("--min_streets", type=int,   default=5,    help="Min OSM edges to classify a tile")
    p.add_argument("--seed",        type=int,   default=42,   help="Random seed for reproducibility")
    p.add_argument("--city_csv",    default=None,
                   help="(Optional) CSV with filename,city,lat,lon for PNG tiles")
    p.add_argument("--debug",       action="store_true",    help="Verbose debug logging")
    return p.parse_args()
 
 
def main():
    args = parse_args()
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
 
    # Validate split ratios
    test_ratio = round(1.0 - args.train - args.val, 6)
    if test_ratio < 0:
        sys.exit("ERROR: --train + --val must be ≤ 1.0")
 
    log.info(f"Split ratios  →  train={args.train}  val={args.val}  test={test_ratio}")
 
    # ── create output structure ──
    make_output_dirs(args.output_dir)
 
    # ── collect & classify tiles ──
    tiles = collect_tiles(args.tiles_dir)
    if not tiles:
        sys.exit(f"No .tif/.tiff files found in {args.tiles_dir}")
 
    classified = classify_all_tiles(tiles, min_streets=args.min_streets)
 
    if not any(classified.values()):
        sys.exit("No tiles could be classified. Check that your tiles are valid GeoTIFFs with CRS info.")
 
    # ── warn if any class is severely underrepresented ──
    counts = {lbl: len(paths) for lbl, paths in classified.items()}
    max_count = max(counts.values()) if counts else 1
    for lbl, cnt in counts.items():
        if cnt > 0 and cnt < max_count * 0.5:
            log.warning(
                f"Class '{lbl}' has only {cnt} tiles vs {max_count} max — "
                f"consider collecting more data or using class weights during training."
            )
 
    # ── split and copy ──
    split_and_copy(classified, args.output_dir, args.train, args.val, seed=args.seed)
 
    log.info("✓ Done. Your dataset/ folder is ready for model training.")
 
 
if __name__ == "__main__":
    main()