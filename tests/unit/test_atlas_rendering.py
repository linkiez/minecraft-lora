import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from atlas_rendering import is_atlas_texture
from qwen_texture_processing import process_texture

ENTITY = Path("assets/minecraft/textures/entity/cat/red.png")
ORANGE = (230, 140, 30, 255)


def write_atlas(path: Path) -> None:
    """Two orange UV islands on transparency, one of them half translucent, 32x16."""
    atlas = Image.new("RGBA", (32, 16), (0, 0, 0, 0))
    atlas.paste(ORANGE, (2, 2, 12, 12))
    atlas.paste((230, 140, 30, 160), (18, 4, 28, 10))
    atlas.save(path)


def run(tmp_path: Path, render, native_alpha: bool = True, relative: Path = ENTITY) -> Image.Image:
    write_atlas(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / relative, output_root, tmp_path / "refs",
        resolution=256, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=native_alpha,
    )
    return Image.open(output_root / relative).convert("RGBA")


def test_model_sees_an_opaque_atlas_without_island_edges(tmp_path: Path) -> None:
    received: list[Image.Image] = []
    bodies: list[str | None] = []

    def render(frame: Image.Image, _: str, __: str, ___: str | None, **options: str) -> Image.Image:
        received.append(frame)
        bodies.append(options.get("body"))
        return Image.new("RGBA", (512, 256), ORANGE)

    run(tmp_path, render)

    alpha = np.asarray(received[0].convert("RGBA").getchannel("A"))
    rgb = np.asarray(received[0].convert("RGB"))
    assert alpha.min() == 255
    assert tuple(rgb[0, 0]) == ORANGE[:3]  # the gap takes the nearest island's colour, not black
    assert bodies == ["atlas"]


def test_output_keeps_the_exact_pixel_aligned_source_alpha(tmp_path: Path) -> None:
    result = run(tmp_path, lambda *_, **__: Image.new("RGBA", (512, 256), ORANGE))

    alpha = np.asarray(result.getchannel("A"))
    scale = result.width // 32
    assert set(np.unique(alpha)) == {0, 160, 255}  # no ramp around the islands
    assert alpha[3 * scale, 2 * scale] == 255 and alpha[3 * scale, 2 * scale - 1] == 0


def test_hue_drift_of_the_drawing_is_pulled_back_to_the_source(tmp_path: Path) -> None:
    image = run(tmp_path, lambda *_, **__: Image.new("RGBA", (512, 256), (200, 30, 30, 255)))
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


def test_a_generic_texture_laid_out_as_a_uv_atlas_takes_the_atlas_path(tmp_path: Path) -> None:
    received: list[Image.Image] = []

    def render(frame: Image.Image, *_: str | None, **__: str) -> Image.Image:
        received.append(frame)
        return Image.new("RGBA", (512, 256), ORANGE)

    run(tmp_path, render, relative=Path("assets/mod/textures/models/armor/robe_layer_1.png"))

    assert np.asarray(received[0].convert("RGBA").getchannel("A")).min() == 255


def test_a_single_island_generic_texture_is_not_an_atlas() -> None:
    icon = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    icon.paste(ORANGE, (4, 4, 12, 12))

    assert not is_atlas_texture(Path("assets/mod/textures/mob_effect/haste.png"), icon)
    assert not is_atlas_texture(Path("assets/mod/textures/particle/spark.png"), Image.new("RGBA", (16, 16), ORANGE))


def test_model_folders_are_atlases_even_when_their_islands_touch() -> None:
    blob = Image.new("RGBA", (64, 32), (0, 0, 0, 0))
    blob.paste(ORANGE, (0, 0, 40, 20))
    blob.paste(ORANGE, (10, 20, 30, 32))  # one irregular island, as a chest or armour sheet often is

    assert is_atlas_texture(Path("assets/quark/textures/quark_variant_chests/ancient/left.png"), blob)
    assert is_atlas_texture(Path("assets/mod/textures/models/armor/robe_layer_1.png"), blob)
    assert not is_atlas_texture(Path("assets/mod/textures/painting/wind.png"), blob)


def test_colour_correction_does_not_spread_a_small_bright_detail_onto_its_neighbours(tmp_path: Path) -> None:
    def render(frame: Image.Image, *_: str | None, **__: str) -> Image.Image:
        drawing = Image.new("RGB", (512, 256), (60, 60, 140))  # a blue shirt ...
        drawing.paste((250, 220, 40), (64, 64, 96, 96))  # ... with a small yellow badge
        return drawing

    write_atlas(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / ENTITY, output_root, tmp_path / "refs",
        resolution=256, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=True,
    )
    result = np.asarray(Image.open(output_root / ENTITY).convert("RGB")).astype(int)
    # The output is half the drawing's size, so the badge covers 32..48; these shirt pixels are 4 px from it.
    beside = result[40, 52]
    far = result[20, 20]

    assert np.abs(beside - far).max() <= 3  # no yellow halo around the badge
