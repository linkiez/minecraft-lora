import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from mosaic_detection import MOSAIC_LIMIT, mosaic_score


def disk(fill) -> Image.Image:
    image = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((112, 112, 912, 912), fill=fill)
    return image


def test_smooth_cartoon_shape_is_not_a_mosaic() -> None:
    image = disk((60, 160, 80, 255))
    pixels = np.asarray(image).copy()
    ramp = np.linspace(0, 80, 1024, dtype=np.float32)
    pixels[..., 1] = np.clip(pixels[..., 1] + ramp[None, :], 0, 255).astype(np.uint8)
    smooth = Image.fromarray(pixels, "RGBA")
    ImageDraw.Draw(smooth).ellipse((300, 300, 700, 700), outline=(20, 20, 20, 255), width=12)

    assert mosaic_score(smooth) < MOSAIC_LIMIT


def test_patch_of_copied_pixel_art_is_a_mosaic() -> None:
    image = disk((60, 160, 80, 255))
    cells = np.random.default_rng(0).integers(40, 220, size=(10, 10, 3), dtype=np.uint8)
    patch = Image.fromarray(cells, "RGB").resize((320, 320), Image.Resampling.NEAREST)
    image.paste(patch, (352, 352))

    assert mosaic_score(image) > MOSAIC_LIMIT


def test_score_ignores_resolution() -> None:
    image = disk((60, 160, 80, 255))
    cells = np.random.default_rng(1).integers(40, 220, size=(10, 10, 3), dtype=np.uint8)
    image.paste(Image.fromarray(cells, "RGB").resize((320, 320), Image.Resampling.NEAREST), (352, 352))

    assert mosaic_score(image.resize((512, 512), Image.Resampling.NEAREST)) > MOSAIC_LIMIT
