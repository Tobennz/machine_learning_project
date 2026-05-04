"""
review_with_classification.py
------------------------------
Opens each tile, runs the OSM street-pattern classifier, shows you the result,
then lets YOU decide whether to keep or delete it.

USAGE
    python3 scripts/review_with_classification.py --folder dataset/train/radial
    python3 scripts/review_with_classification.py --folder dataset/train/radial --prefix chengdu

    # Override the expected class if your folder name is non-standard:
    python3 scripts/review_with_classification.py --folder my_tiles --expected_class radial

HOW CLASSIFICATION WORKS FOR PNG TILES
    The script reads the city name from the filename prefix (e.g. 'chengdu_tile_0.png'
    -> looks up 'chengdu') and queries OSM for that location automatically.
    Cities already in the lookup table: Tehran, Milan, Washington DC, Paris, Moscow,
    Berlin, Budapest, Amsterdam, Brussels, Chengdu, Sun City, Barcelona, Chicago,
    New York, Tokyo, Houston, Phoenix, Melbourne, Denver, Portland, London, Cairo,
    Istanbul, Mumbai, Nairobi, Lagos, Marrakech, Sao Paulo, Singapore, Delhi, and more.
    To add a new city, open the script and add one line to CITY_COORDS:
        "my_city": (lat, lon),

CONTROLS
    K  or  ENTER  ->  Keep tile
    D             ->  Delete tile
    S             ->  Skip (don't decide yet)
    Q             ->  Quit (saves progress, re-run to continue)

REQUIREMENTS
    pip install rasterio osmnx shapely Pillow tqdm
"""

import argparse
import logging
import os
import sys
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Optional

import numpy as np

# -- optional deps with friendly errors --------------------------------------
try:
    import rasterio
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds
except ImportError:
    sys.exit("Missing rasterio.  Run:  pip install rasterio")

try:
    import osmnx as ox
except ImportError:
    sys.exit("Missing osmnx.  Run:  pip install osmnx")

try:
    from PIL import Image  # noqa: F401
except ImportError:
    sys.exit("Missing Pillow.  Run:  pip install Pillow")

try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kw: x

# -- logging -----------------------------------------------------------------
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# -- ANSI colours ------------------------------------------------------------
def _supports_color():
    return sys.platform != "win32" or os.environ.get("TERM") == "xterm"

if _supports_color():
    GREEN  = "\033[92m"
    YELLOW = "\033[93m"
    RED    = "\033[91m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
else:
    GREEN = YELLOW = RED = CYAN = BOLD = RESET = ""


# ----------------------------------------------------------------------------
# CLASSIFICATION
# ----------------------------------------------------------------------------

def tile_bbox_wgs84(tile_path: Path):
    """Return (west, south, east, north) in WGS-84, or None on failure."""
    try:
        with rasterio.open(tile_path) as src:
            bounds = src.bounds
            crs    = src.crs
            if crs is None:
                log.warning(f"No CRS in {tile_path.name} -- cannot classify")
                return None
            if crs.to_epsg() != 4326:
                west, south, east, north = transform_bounds(
                    crs, CRS.from_epsg(4326),
                    bounds.left, bounds.bottom, bounds.right, bounds.top,
                )
            else:
                west, south, east, north = (
                    bounds.left, bounds.bottom, bounds.right, bounds.top
                )
        return (west, south, east, north)
    except Exception as e:
        log.warning(f"Could not read {tile_path.name}: {e}")
        return None


def get_street_network(bbox_wgs84):
    west, south, east, north = bbox_wgs84
    try:
        # Handle OSMnx v1 vs v2 API breaking change
        if int(ox.__version__.split('.')[0]) >= 2:
            G = ox.graph_from_bbox(
                bbox=(west, south, east, north),
                network_type="drive",
                simplify=True,
            )
        else:
            G = ox.graph_from_bbox(
                north, south, east, west,
                network_type="drive",
                retain_all=False,
                simplify=True,
            )
        return G
    except Exception as e:
        log.debug(f"OSM query failed: {e}")
        return None


def bearing_histogram(G):
    bearings = []
    for u, v, data in G.edges(data=True):
        try:
            b = data.get("bearing", None)
            if b is None:
                y1, x1 = G.nodes[u]["y"], G.nodes[u]["x"]
                y2, x2 = G.nodes[v]["y"], G.nodes[v]["x"]
                b = (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + 360) % 360
            bearings.append(b % 180)
        except Exception:
            continue
    return np.array(bearings)


def intersection_degree_stats(G):
    degrees = [d for _, d in G.degree() if d >= 3]
    if not degrees:
        return 0.0, 0.0
    return float(np.mean(degrees)), float(np.std(degrees))


def classify_tile(G, min_streets=5):
    """Return 'grid', 'radial', 'organic', or 'unknown'."""
    if G is None or G.number_of_edges() < min_streets:
        return "unknown"

    try:
        G = ox.bearing.add_edge_bearings(G)
    except Exception:
        pass

    bearings = bearing_histogram(G)
    if len(bearings) < min_streets:
        return "unknown"

    mean_deg, std_deg = intersection_degree_stats(G)

    hist, bin_edges = np.histogram(bearings, bins=36, range=(0, 180))
    hist_norm = hist / hist.sum()

    peak_indices = np.argsort(hist_norm)[::-1][:2]
    peak_angles  = bin_edges[peak_indices] + 2.5
    peak_weight  = hist_norm[peak_indices].sum()

    angle_diff    = abs(peak_angles[0] - peak_angles[1])
    is_orthogonal = (75 <= angle_diff <= 105) or (75 <= (180 - angle_diff) <= 105)

    if is_orthogonal and peak_weight >= 0.40 and mean_deg >= 3.5:
        return "grid"

    bearing_entropy = -np.sum(
        hist_norm[hist_norm > 0] * np.log(hist_norm[hist_norm > 0])
    )
    max_entropy = np.log(36)

    if (
        bearing_entropy / max_entropy >= 0.75
        and mean_deg >= 3.8
        and std_deg >= 1.0
    ):
        return "radial"

    return "organic"


# ----------------------------------------------------------------------------
# HELPERS
# ----------------------------------------------------------------------------

LABEL_COLOUR = {
    "grid":    GREEN,
    "radial":  CYAN,
    "organic": YELLOW,
    "unknown": RED,
}


def label_badge(label: str) -> str:
    colour = LABEL_COLOUR.get(label, RESET)
    return f"{colour}{BOLD}[{label.upper()}]{RESET}"


def infer_expected_class(folder: Path) -> Optional[str]:
    """Try to guess the intended class from the folder path."""
    for part in reversed(folder.parts):
        if part in ("grid", "radial", "organic"):
            return part
    return None


def open_in_viewer(path: Path):
    """Open image in the native OS viewer without blocking or shell injection."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform == "win32":
            os.startfile(str(path))
        else:
            subprocess.Popen(
                ["xdg-open", str(path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
    except Exception as e:
        log.warning(f"Could not open viewer for {path.name}: {e}")


# ----------------------------------------------------------------------------
# BUILT-IN CITY LOOKUP  (lat, lon of city centre)
# ----------------------------------------------------------------------------
# The script extracts the city name from the tile filename prefix.
# e.g.  "chengdu_tile_042.png"  ->  looks up "chengdu"
# To add a new city just add one line below.

CITY_COORDS = {
    # -- radial sources ------------------------------------------------------
    "tehran":          (35.6892,  51.3890),
    "milan":           (45.4654,   9.1859),
    "washington":      (38.9072, -77.0369),
    "dc":              (38.9072, -77.0369),
    "washington_dc":   (38.9072, -77.0369),
    "paris":           (48.8566,   2.3522),
    "moscow":          (55.7558,  37.6173),
    "berlin":          (52.5200,  13.4050),
    "budapest":        (47.4979,  19.0402),
    "amsterdam":       (52.3676,   4.9041),
    "brussels":        (50.8503,   4.3517),
    "chengdu":         (30.6580, 104.0660),
    "sun_city":        (33.6596, -112.2776),
    "suncity":         (33.6596, -112.2776),
    # -- grid sources --------------------------------------------------------
    "barcelona":       (41.3851,   2.1734),
    "chicago":         (41.8781, -87.6298),
    "new_york":        (40.7128, -74.0060),
    "nyc":             (40.7128, -74.0060),
    "tokyo":           (35.6762, 139.6503),
    "houston":         (29.7604, -95.3698),
    "phoenix":         (33.4484, -112.0740),
    "melbourne":       (-37.8136, 144.9631),
    "manhattan":       (40.7831, -73.9712),
    "denver":          (39.7392, -104.9903),
    "portland":        (45.5051, -122.6750),
    "salt_lake":       (40.7608, -111.8910),
    "guadalajara":     (20.6597, -103.3496),
    "buenos_aires":    (-34.6037,  -58.3816),
    "santiago":        (-33.4489,  -70.6693),
    # -- organic sources -----------------------------------------------------
    "london":          (51.5074,  -0.1278),
    "cairo":           (30.0444,  31.2357),
    "istanbul":        (41.0082,  28.9784),
    "mumbai":          (19.0760,  72.8777),
    "nairobi":         (-1.2921,  36.8219),
    "lagos":           ( 6.5244,   3.3792),
    "marrakech":       (31.6295,  -7.9811),
    "fez":             (34.0181,  -5.0078),
    "sao_paulo":       (-23.5505, -46.6333),
    "singapore":       ( 1.3521, 103.8198),
    "delhi":           (28.6139,  77.2090),
    "dhaka":           (23.8103,  90.4125),
    "karachi":         (24.8607,  67.0011),
}

HALF_DEG = 0.0023   # ~256 px at ~10 m/px Sentinel-2


def city_bbox_from_filename(filename: str):
    """
    Extract city name from tile filename and return its bbox.
    e.g. 'chengdu_tile_042.png' -> (west, south, east, north)
    Returns None if city not found in CITY_COORDS.
    """
    stem  = Path(filename).stem.lower()
    parts = stem.split("_")
    for end in range(len(parts), 0, -1):
        candidate = "_".join(parts[:end])
        if candidate in CITY_COORDS:
            lat, lon = CITY_COORDS[candidate]
            return (lon - HALF_DEG, lat - HALF_DEG,
                    lon + HALF_DEG, lat + HALF_DEG)
    return None


# ----------------------------------------------------------------------------
# MAIN REVIEW LOOP
# ----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Review tiles with automatic OSM classification hints."
    )
    p.add_argument("--folder",         required=True,
                   help="Folder of .png / .tif tiles to review")
    p.add_argument("--expected_class", default=None,
                   choices=["grid", "radial", "organic"],
                   help="Expected class (inferred from folder name if omitted)")
    p.add_argument("--prefix",         default=None,
                   help="Only review tiles whose filename starts with this prefix")
    p.add_argument("--min_streets",    type=int, default=5,
                   help="Min OSM edges required to classify (default 5)")
    p.add_argument("-v", "--verbose",  action="store_true",
                   help="Show DEBUG-level OSM logs")
    return p.parse_args()


def main():
    args   = parse_args()
    folder = Path(args.folder)

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not folder.exists():
        sys.exit(f"Folder not found: {folder}")

    # Collect tiles
    tiles = sorted(
        list(folder.glob("*.png"))
        + list(folder.glob("*.tif"))
        + list(folder.glob("*.tiff"))
    )
    if args.prefix:
        tiles = [t for t in tiles if t.name.startswith(args.prefix)]

    if not tiles:
        sys.exit(f"No tiles found in {folder}")

    expected = args.expected_class or infer_expected_class(folder)

    # -- header --------------------------------------------------------------
    print()
    print(f"{BOLD}  Tile Reviewer + OSM Classifier{RESET}")
    print(f"  Folder  : {folder}")
    print(f"  Tiles   : {len(tiles)}")
    print(f"  Expected: {label_badge(expected) if expected else f'{YELLOW}(not set){RESET}'}")
    print()
    print("  Controls:")
    print(f"    {BOLD}K{RESET} or {BOLD}ENTER{RESET}  ->  Keep")
    print(f"    {BOLD}D{RESET}             ->  Delete")
    print(f"    {BOLD}S{RESET}             ->  Skip (decide later)")
    print(f"    {BOLD}Q{RESET}             ->  Quit")
    print()

    stats        = defaultdict(int)
    class_counts = defaultdict(int)

    for i, tile_path in enumerate(tiles, 1):
        print(f"  {BOLD}[{i}/{len(tiles)}]{RESET}  {tile_path.name}")

        # -- classify --------------------------------------------------------
        suffix = tile_path.suffix.lower()
        if suffix in (".tif", ".tiff"):
            bbox  = tile_bbox_wgs84(tile_path)
            G     = get_street_network(bbox) if bbox else None
            label = classify_tile(G, min_streets=args.min_streets)
        else:
            bbox = city_bbox_from_filename(tile_path.name)
            if bbox:
                G     = get_street_network(bbox)
                label = classify_tile(G, min_streets=args.min_streets)
            else:
                label     = "unknown"
                city_hint = tile_path.stem.split("_")[0]
                print(f"  {YELLOW}  ! City '{city_hint}' not in lookup table -- add it to CITY_COORDS{RESET}")

        class_counts[label] += 1

        # -- display result --------------------------------------------------
        badge = label_badge(label)

        if expected and label != "unknown":
            if label == expected:
                verdict = f"{GREEN}MATCH{RESET}"
            else:
                verdict = f"{RED}{BOLD}MISMATCH  (OSM says {label}, folder is {expected}){RESET}"
        else:
            verdict = ""

        print(f"  OSM classification: {badge}  {verdict}")

        if label == "unknown":
            if suffix in (".tif", ".tiff"):
                print(f"  {YELLOW}  -> Too few streets in OSM bbox{RESET}")
            else:
                print(f"  {YELLOW}  -> Add this city to CITY_COORDS in the script{RESET}")

        # -- open viewer -----------------------------------------------------
        open_in_viewer(tile_path)

        # -- prompt ----------------------------------------------------------
        while True:
            try:
                choice = input(f"  {BOLD}Keep / Delete / Skip / Quit{RESET}  [K/D/S/Q]: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print("\n\n  Interrupted -- progress saved up to this point.")
                _print_summary(stats, class_counts, len(tiles), i)
                return

            if choice in ("k", ""):
                stats["kept"] += 1
                print(f"  {GREEN}Kept{RESET}")
                break
            elif choice == "d":
                tile_path.unlink(missing_ok=True)
                stats["deleted"] += 1
                print(f"  {RED}Deleted{RESET}")
                break
            elif choice == "s":
                stats["skipped"] += 1
                print(f"  {YELLOW}Skipped{RESET}")
                break
            elif choice == "q":
                print(f"\n  Quit early at tile {i}/{len(tiles)}.")
                _print_summary(stats, class_counts, len(tiles), i - 1)
                return
            else:
                print("  Please press K, D, S, or Q.")

        print()

    _print_summary(stats, class_counts, len(tiles), len(tiles))


def _print_summary(stats, class_counts, total, reviewed):
    print()
    print(f"  {BOLD}--- Session summary ---{RESET}")
    print(f"  Reviewed : {reviewed} / {total}")
    print(f"  Kept     : {GREEN}{stats['kept']}{RESET}")
    print(f"  Deleted  : {RED}{stats['deleted']}{RESET}")
    print(f"  Skipped  : {YELLOW}{stats['skipped']}{RESET}")
    print()
    print(f"  {BOLD}OSM label distribution:{RESET}")
    for label in ("grid", "radial", "organic", "unknown"):
        count = class_counts.get(label, 0)
        if count:
            print(f"    {label_badge(label):30s}  {count}")
    print()


if __name__ == "__main__":
    main()