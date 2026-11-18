import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_cutout_keying import KEY_COLOURS
from qwen_texture_processing import process_texture

RELATIVE_PATH = Path("assets/mod/textures/block/sprout.png")
OBJECT_COLOUR = (60, 160, 40)


def write_cutout_source(path: Path, alpha_value: int = 255) -> None:
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (8, 12), (*OBJECT_COLOUR, alpha_value)), (4, 2))
    frame.paste((0, 0, 0, 0), (4, 2, 8, 8))  # an L shape: rectangular islands would be treated as a UV sheet
    frame.save(path)


def run_process(tmp_path: Path, render) -> Image.Image:
    source = tmp_path / "source.png"
    output_root = tmp_path / "pack"
    process_texture(
        source, output_root / RELATIVE_PATH, output_root, tmp_path / "refs",
        resolution=64, normal_strength=2.0, render_frame=render, overwrite=False,
    )
    return Image.open(output_root / RELATIVE_PATH).convert("RGBA")


def keyed_render(frame: Image.Image) -> Image.Image:
    """Stand-in model: redraws a slightly different shape on the same flat background it was given."""
    background = frame.convert("RGB").getpixel((0, 0))
    drawing = Image.new("RGB", (64, 64), background)
    drawing.paste(Image.new("RGB", (28, 44), (20, 200, 60)), (18, 8))
    return drawing


def test_cutout_block_is_rendered_on_a_key_colour_and_keyed_out_by_script(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    seen: list[tuple[tuple[int, int, int], str]] = []

    def render(frame: Image.Image, prompt: str, _: str, __: str) -> Image.Image:
        seen.append((frame.convert("RGB").getpixel((0, 0)), prompt))
        return keyed_render(frame)

    result = run_process(tmp_path, render)

    assert len(seen) == 1
    corner_colour, prompt = seen[0]
    assert corner_colour in KEY_COLOURS.values()
    assert "flat solid" in prompt and "background" in prompt
    alpha = np.asarray(result.getchannel("A"))
    assert alpha[32, 32] == 255 and alpha[2, 2] == 0 and alpha[32, 60] == 0
    visible = np.asarray(result)[alpha > 0][:, :3].astype(float)
    key = np.array(corner_colour, dtype=float)
    assert np.linalg.norm(visible - key, axis=1).min() > 100


def test_glass_content_is_drawn_solid_on_the_key_and_gets_its_source_opacity_back(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png", alpha_value=120)
    seen: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []

    def render(frame: Image.Image, _: str, __: str, ___: str) -> Image.Image:
        rgb = frame.convert("RGB")
        seen.append((rgb.getpixel((0, 0)), rgb.getpixel((8, 8))))
        return keyed_render(frame)

    result = run_process(tmp_path, render)

    assert seen[0][0] in KEY_COLOURS.values() and seen[0][1] == OBJECT_COLOUR  # flattened without blending the key in
    assert abs(result.getpixel((32, 32))[3] - 120) <= 2
    assert result.getpixel((2, 2))[3] == 0


def test_failed_keying_tries_another_key_then_falls_back_to_the_source_alpha(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    seen: list[tuple[int, int, int]] = []
    keys = set(KEY_COLOURS.values())

    def render(frame: Image.Image, _: str, __: str, ___: str) -> Image.Image:
        corner = frame.convert("RGB").getpixel((0, 0))
        seen.append(corner)
        if corner in keys:  # the model paints the whole tile in the key colour, so nothing can be keyed
            return Image.new("RGB", (64, 64), corner)
        return Image.new("RGB", (64, 64), (20, 200, 60))

    result = run_process(tmp_path, render)

    # Two keys on each of the two seeds, then the non-key render of the source-alpha path.
    assert len(seen) == 5 and len(set(seen[:2])) == 2 and seen[-1] == OBJECT_COLOUR
    assert result.getpixel((32, 32))[3] == 255 and result.getpixel((2, 2))[3] == 0


def test_render_tinted_by_the_key_is_retried_on_a_key_clear_of_the_drawing(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    seen: list[tuple[int, int, int]] = []

    def render(frame: Image.Image, _: str, __: str, ___: str) -> Image.Image:
        background = frame.convert("RGB").getpixel((0, 0))
        seen.append(background)
        drawing = Image.new("RGB", (64, 64), background)
        # The first attempt draws in a hue close to its own key; the retry draws in a clean colour.
        colour = tuple(int(channel * 0.75) for channel in background) if len(seen) == 1 else (200, 120, 20)
        drawing.paste(Image.new("RGB", (28, 44), colour), (18, 8))
        return drawing

    result = run_process(tmp_path, render)

    assert len(seen) == 2 and seen[0] != seen[1]
    visible = np.asarray(result)[np.asarray(result)[..., 3] > 200][:, :3]
    assert (visible[:, 2] < 100).all()  # no magenta-tinted pixels: the clean second render was used


def test_animated_cutout_block_keeps_the_per_frame_source_alpha_path(tmp_path: Path) -> None:
    sheet = Image.new("RGBA", (16, 32), (0, 0, 0, 0))
    for index in range(2):
        sheet.paste(Image.new("RGBA", (8, 12), (*OBJECT_COLOUR, 255)), (4, index * 16 + 2))
    sheet.save(tmp_path / "source.png")
    Path(f"{tmp_path / 'source.png'}.mcmeta").write_text('{"animation": {}}')
    seen: list[str] = []

    def render(frame: Image.Image, prompt: str, _: str, __: str) -> Image.Image:
        seen.append(prompt)
        return Image.new("RGB", (64, 64), (20, 200, 60))

    run_process(tmp_path, render)

    assert len(seen) == 1 and "flat solid" not in seen[0]


def test_uv_sheet_is_never_keyed_and_keeps_the_exact_source_outline(tmp_path: Path) -> None:
    sheet = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    sheet.paste(Image.new("RGBA", (6, 6), (*OBJECT_COLOUR, 255)), (1, 1))
    sheet.paste(Image.new("RGBA", (6, 6), (*OBJECT_COLOUR, 255)), (9, 9))
    sheet.save(tmp_path / "source.png")
    prompts: list[str] = []

    def render(_: Image.Image, prompt: str, __: str, ___: str) -> Image.Image:
        prompts.append(prompt)
        return Image.new("RGB", (64, 64), (200, 120, 20))

    result = run_process(tmp_path, render)

    assert len(prompts) == 1 and "flat solid" not in prompts[0]
    assert result.getpixel((16, 16))[3] == 255 and result.getpixel((48, 48))[3] == 255
    assert result.getpixel((48, 12))[3] == 0 and result.getpixel((12, 48))[3] == 0


def test_drawing_that_abandons_the_layout_is_redrawn_on_another_seed(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    seeds: list[str] = []

    def render(frame: Image.Image, _: str, __: str, seed: str) -> Image.Image:
        seeds.append(seed)
        if len(set(seeds)) == 1:  # first seed: one large object over the whole tile
            background = frame.convert("RGB").getpixel((0, 0))
            drawing = Image.new("RGB", (64, 64), background)
            drawing.paste(Image.new("RGB", (60, 60), (20, 200, 60)), (2, 2))
            return drawing
        return keyed_render(frame)

    result = run_process(tmp_path, render)

    assert len(set(seeds)) == 2
    assert result.getpixel((40, 40))[:3] != OBJECT_COLOUR and result.getpixel((2, 2))[3] == 0


def test_item_icon_is_keyed_with_the_item_prompt(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    prompts: list[str] = []

    def render(frame: Image.Image, prompt: str, _: str, __: str) -> Image.Image:
        prompts.append(prompt)
        return keyed_render(frame)

    output_root = tmp_path / "pack"
    relative = Path("assets/mod/textures/item/gem.png")
    process_texture(
        tmp_path / "source.png", output_root / relative, output_root, tmp_path / "refs",
        resolution=64, normal_strength=2.0, render_frame=render, overwrite=False,
    )
    result = Image.open(output_root / relative).convert("RGBA")

    assert "inventory icon" in prompts[0] and "background is one flat solid" in prompts[0]
    assert result.getpixel((32, 32))[3] == 255 and result.getpixel((2, 2))[3] == 0


def test_item_whose_keying_fails_keeps_the_source_alpha(tmp_path: Path) -> None:
    write_cutout_source(tmp_path / "source.png")
    keys = set(KEY_COLOURS.values())

    def render(frame: Image.Image, _: str, __: str, ___: str) -> Image.Image:
        corner = frame.convert("RGB").getpixel((0, 0))
        if corner in keys:  # nothing can be keyed
            return Image.new("RGB", (64, 64), corner)
        return Image.new("RGB", (64, 64), (20, 200, 60))  # the model paints its own opaque backdrop

    output_root = tmp_path / "pack"
    relative = Path("assets/mod/textures/item/gem.png")
    process_texture(
        tmp_path / "source.png", output_root / relative, output_root, tmp_path / "refs",
        resolution=64, normal_strength=2.0, render_frame=render, overwrite=False,
    )
    result = Image.open(output_root / relative).convert("RGBA")

    assert result.getpixel((40, 40))[3] == 255 and result.getpixel((2, 2))[3] == 0
