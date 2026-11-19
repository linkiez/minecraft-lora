import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_texture_processing import process_texture

ITEM = Path("assets/mod/textures/item/gem.png")
# Particles (like cutout blocks) are clipped to the source silhouette; items keep the shape the model drew.
PARTICLE = Path("assets/mod/textures/particle/gem.png")
RED = (200, 40, 40, 255)


def write_source(path: Path) -> None:
    """Red L shape on transparency, 16 px."""
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(RED, (4, 2, 12, 14))
    frame.paste((0, 0, 0, 0), (4, 2, 8, 8))
    frame.save(path)


def run(tmp_path: Path, render, relative: Path = ITEM) -> Image.Image:
    write_source(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / relative, output_root, tmp_path / "refs",
        resolution=64, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=True,
    )
    return Image.open(output_root / relative).convert("RGBA")


def drawing_like_source(size: int = 64, background_alpha: int = 8, inside_alpha: int = 254) -> Image.Image:
    """What Qwen-Image-2.1 returns: the shape in green, a near-zero background, a not-quite-opaque interior."""
    image = Image.new("RGBA", (size, size), (90, 90, 90, background_alpha))
    unit = size // 16
    image.paste((20, 200, 60, inside_alpha), (4 * unit, 2 * unit, 12 * unit, 14 * unit))
    image.paste((90, 90, 90, background_alpha), (4 * unit, 2 * unit, 8 * unit, 8 * unit))
    return image


def test_native_alpha_drawing_is_kept_with_a_clean_background_and_solid_interior(tmp_path: Path) -> None:
    calls: list[Image.Image] = []

    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        calls.append(frame)
        return drawing_like_source()

    result = run(tmp_path, render)

    assert calls[0].mode == "RGBA" and calls[0].getpixel((0, 0))[3] == 0  # the model receives the real alpha
    assert result.getpixel((40, 40)) == (20, 200, 60, 255)
    assert result.getpixel((2, 2))[3] == 0 and result.getpixel((20, 20))[3] == 0


def test_native_alpha_drawing_that_leaves_the_layout_falls_back_to_the_source_outline(tmp_path: Path) -> None:
    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        image.paste((20, 200, 60, 255), (2, 2, 62, 62))  # one big object over the whole tile
        return image

    result = run(tmp_path, render, PARTICLE)
    alpha = np.asarray(result.getchannel("A"))

    assert alpha[40, 40] == 255 and alpha[2, 2] == 0 and alpha[20, 20] == 0


def test_drawing_cut_at_the_silhouette_keeps_a_sharp_edge(tmp_path: Path) -> None:
    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        image = drawing_like_source(1024)
        image.paste((20, 200, 60, 254), (4 * 64 - 60, 2 * 64, 4 * 64, 14 * 64))  # spills left past the silhouette
        return image

    write_source(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / PARTICLE, output_root, tmp_path / "refs",
        resolution=1024, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=True,
    )
    alpha = np.asarray(Image.open(output_root / PARTICLE).getchannel("A"))[10 * 64, 4 * 64 - 64 : 4 * 64]

    assert alpha[0] == 0 and alpha[-1] == 255
    assert np.count_nonzero((alpha > 10) & (alpha < 245)) <= 4  # was an 18 px ramp


def test_drawing_with_a_pixel_art_patch_is_redrawn_on_another_seed(tmp_path: Path) -> None:
    seeds: list[str | None] = []

    def render(frame: Image.Image, _: str, __: str, seed: str | None) -> Image.Image:
        seeds.append(seed)
        image = drawing_like_source(1024)
        if len(seeds) == 1:
            cells = np.random.default_rng(0).integers(40, 220, size=(16, 8, 3), dtype=np.uint8)  # 32 px cells, as the model draws them
            image.paste(Image.fromarray(cells, "RGB").resize((256, 512), Image.Resampling.NEAREST), (8 * 64, 8 * 64))
        return image

    write_source(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / ITEM, output_root, tmp_path / "refs",
        resolution=1024, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=True,
    )

    assert len(seeds) == 2 and seeds[0] != seeds[1]
    assert Image.open(output_root / ITEM).convert("RGBA").getpixel((9 * 64, 10 * 64)) == (20, 200, 60, 255)



def run_glow_source(tmp_path: Path, render) -> Image.Image:
    """A body with a few detached glow pixels above and below it, the way "unique" jewellery is drawn."""
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(RED, (4, 4, 12, 12))
    frame.paste((255, 40, 120, 255), (3, 1, 13, 2))
    frame.paste((255, 40, 120, 255), (3, 14, 13, 15))
    frame.save(tmp_path / "source.png")
    output_root = tmp_path / "pack"
    process_texture(
        tmp_path / "source.png", output_root / PARTICLE, output_root, tmp_path / "refs",
        resolution=1024, normal_strength=2.0, render_frame=render, overwrite=False, native_alpha=True,
    )
    return Image.open(output_root / PARTICLE).convert("RGBA")


def test_drawing_that_drops_thin_glow_pixels_keeps_its_own_alpha(tmp_path: Path) -> None:
    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        image = Image.new("RGBA", (1024, 1024), (255, 0, 255, 0))  # what hides under the transparency
        image.paste((20, 200, 60, 255), (4 * 64, 4 * 64, 12 * 64, 12 * 64))
        return image

    result = np.asarray(run_glow_source(tmp_path, render))

    visible = result[..., 3] > 0
    assert not (visible & (result[..., 0] > 200) & (result[..., 2] > 200)).any()  # no hidden magenta shows
    assert result[int(1.5 * 64), 8 * 64, 3] == 0 and tuple(result[8 * 64, 8 * 64]) == (20, 200, 60, 255)


def test_item_keeps_the_shape_the_model_drew_beyond_the_source_outline(tmp_path: Path) -> None:
    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        image = drawing_like_source(64)
        image.paste((20, 200, 60, 254), (12, 8, 16, 56))  # a handle drawn left of the source outline
        image.paste((20, 200, 60, 254), (52, 4, 60, 60))  # and a thick rim on the right
        return image

    result = run(tmp_path, render)

    assert result.getpixel((13, 30))[3] == 255 and result.getpixel((57, 30))[3] == 255
    assert result.getpixel((2, 2))[3] == 0


def test_item_drawing_that_touches_the_edges_is_shrunk_inside_a_margin(tmp_path: Path) -> None:
    def render(frame: Image.Image, _: str, __: str, ___: str | None) -> Image.Image:
        image = Image.new("RGBA", (64, 64), (90, 90, 90, 0))
        image.paste((20, 200, 60, 255), (0, 2, 64, 62))  # drawn right up to the left and right edges
        return image

    result = np.asarray(run(tmp_path, render))

    opaque = result[..., 3] > 0
    assert not opaque[:, :4].any() and not opaque[:, -4:].any() and not opaque[:4].any() and not opaque[-4:].any()
    assert tuple(result[32, 32]) == (20, 200, 60, 255)
