import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_texture_processing import process_texture

ENTITY = Path("assets/minecraft/textures/entity/cat/red.png")
ORANGE = (230, 140, 30, 255)


def write_atlas(path: Path) -> None:
    """Two orange UV islands on transparency, one of them half translucent, 32x16."""
    atlas = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
    atlas.paste(ORANGE, (2, 2, 12, 12))
    atlas.paste((230, 140, 30, 160), (18, 4, 28, 10))
    atlas.save(path)


def run(tmp_path: Path, render, native_alpha: bool = True) -> Image.Image:
    write_atlas(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / ENTITY, output_root, tmp_path / "refs",
        resolution=256, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=native_alpha,
    )
    return Image.open(output_root / ENTITY).convert("RGBA")


def test_model_sees_an_opaque_atlas_without_island_edges(tmp_path: Path) -> None:
    received: list[Image.Image] = []

    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        received.append(frame)
        return Image.new("RGBA", (512, 256), ORANGE)

    run(tmp_path, render)

    alpha = np.asarray(received[0].convert("RGBA").getchannel("A"))
    rgb = np.asarray(received[0].convert("RGB"))
    assert alpha.min() == 255
    assert tuple(rgb[0, 0]) == ORANGE[:3]  # the gap takes the nearest island's colour, not black


def test_output_keeps_the_exact_pixel_aligned_source_alpha(tmp_path: Path) -> None:
    result = run(tmp_path, lambda *_: Image.new("RGBA", (512, 256), ORANGE))

    alpha = np.asarray(result.getchannel("A"))
    scale = result.width // 32
    assert set(np.unique(alpha)) == {0, 160, 255}  # no ramp around the islands
    assert alpha[3 * scale, 2 * scale] == 255 and alpha[3 * scale, 2 * scale - 1] == 0


def test_hue_drift_of_the_drawing_is_pulled_back_to_the_source(tmp_path: Path) -> None:
    image = run(tmp_path, lambda *_: Image.new("RGBA", (512, 256), (200, 30, 30, 255)))
    scale = image.width // 32

    _, green, _ = np.asarray(image)[7 * scale, 7 * scale, :3].astype(int)
    assert green > 70  # a pure red drawing comes back towards the orange source


def test_entities_are_not_rendered_without_native_alpha(tmp_path: Path) -> None:
    calls: list[str] = []

    def render(frame: Image.Image, _: str, key: str, ___: str | None) -> Image.Image:
        calls.append(key)
        return frame

    run(tmp_path, render, native_alpha=False)

    assert calls == []
