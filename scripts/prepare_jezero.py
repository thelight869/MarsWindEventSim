"""Prepare the official Jezero scene for a renderer limited to smaller textures."""
import argparse
from pathlib import Path
import shutil
from zipfile import ZipFile

from PIL import Image


TERRAIN = "terrain_scene.usdc"
ALBEDO = "0/terrain_albedo_mars_enhanced.png"


def prepare(source, output, size):
    if not 1 <= size <= 16_384:
        raise ValueError("Texture limit must be between 1 and 16384")
    with ZipFile(source) as package:
        if set(package.namelist()) != {TERRAIN, ALBEDO}:
            raise ValueError("This preparation script expects the official two-file Jezero package")
        with package.open(ALBEDO) as image_stream:
            # This known source is a 20,000 × 20,000 local terrain texture.
            Image.MAX_IMAGE_PIXELS = 400_000_000
            with Image.open(image_stream) as albedo:
                if albedo.size != (20_000, 20_000):
                    raise ValueError(f"Unexpected Jezero texture resolution {albedo.size}")
                albedo.thumbnail((size, size), resample=Image.Resampling.LANCZOS, reducing_gap=2.0)
                output.mkdir(parents=True, exist_ok=False)
                (output / ALBEDO).parent.mkdir()
                albedo.save(output / ALBEDO)
        with package.open(TERRAIN) as src, (output / TERRAIN).open("wb") as dest:
            shutil.copyfileobj(src, dest)
    print(output / TERRAIN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", default=4096, type=int)
    args = parser.parse_args()
    prepare(args.source, args.output, args.size)
