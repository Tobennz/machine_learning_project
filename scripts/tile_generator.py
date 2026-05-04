import rasterio
import os
from PIL import Image
import numpy as np

TILE_SIZE = 256

INPUT_FILES = {
    "tokyo": "data/raw/tokyo_sentinel2.tif",
    "barcelona": "data/raw/barcelona_large.tif",
    "chicago": "data/raw/chicago.tif",
    "paris": "data/raw/paris.tif"
}

OUTPUT_DIR = "data/tiles"

for city, path in INPUT_FILES.items():

    city_output = os.path.join(OUTPUT_DIR, city)
    os.makedirs(city_output, exist_ok=True)

    with rasterio.open(path) as src:

        width = src.width
        height = src.height

        print(f"{city} image size: {width} x {height}")
        print(f"{city} bands: {src.count}")

        tile_count = 0

        for x in range(0, width, TILE_SIZE):
            for y in range(0, height, TILE_SIZE):

                window = rasterio.windows.Window(x, y, TILE_SIZE, TILE_SIZE)

                try:
                    tile = src.read(window=window)
                except:
                    continue

                if tile.shape[1] != TILE_SIZE or tile.shape[2] != TILE_SIZE:
                    continue

                tile = np.transpose(tile, (1,2,0))

                # replace NaN values
                tile = np.nan_to_num(tile)

                tile = tile.astype(np.float32)

                if tile.max() == tile.min():
                    continue

                tile = (tile - tile.min()) / (tile.max() - tile.min())
                tile = (tile * 255).astype(np.uint8)

                img = Image.fromarray(tile[:,:,:3])

                filename = f"{city}_tile_{tile_count}.png"

                img.save(os.path.join(city_output, filename))

                tile_count += 1

        print(f"{city}: generated {tile_count} tiles")
