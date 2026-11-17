import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_cutout_keying import (
    KEY_COLOURS,
    cutout_prompt,
    KeyColour,
    choose_key_colour,
    extract_cutout,
    flatten_on_key,
    is_cutout,
    is_uv_sheet,
    keeps_source_outline,
    leaves_source_layout,
    silhouette_mismatch,
    solidify,
    source_opacity,
    key_alpha,
    key_tint,
    rank_key_colours,
    alternative_key_colour,
)

OBJECT_COLOUR = (200, 40, 40)


def cutout_source(size: int = 8, object_box: tuple[int, int, int, int] = (2, 2, 6, 6)) -> Image.Image:
    """Opaque red square on a fully transparent background."""
    frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    left, top, right, bottom = object_box
    frame.paste(Image.new("RGBA", (right - left, bottom - top), (*OBJECT_COLOUR, 255)), (left, top))
    return frame


def rendered_on_key(key: tuple[int, int, int], size: int, box: tuple[int, int, int, int]) -> Image.Image:
    image = Image.new("RGB", (size, size), key)
    left, top, right, bottom = box
    image.paste(Image.new("RGB", (right - left, bottom - top), OBJECT_COLOUR), (left, top))
    return image


def test_cutout_needs_transparent_background_around_visible_content() -> None:
    assert is_cutout(cutout_source())
    assert not is_cutout(Image.new("RGBA", (8, 8), (10, 20, 30, 255)))
    assert not is_cutout(Image.new("RGBA", (8, 8), (10, 20, 30, 0)))
    assert not is_cutout(Image.new("RGB", (8, 8), (10, 20, 30)))
    translucent = cutout_source()
    translucent.putpixel((3, 3), (200, 40, 40, 120))
    assert is_cutout(translucent)  # partial alpha inside the content does not stop it from being a cutout
    assert not is_cutout(Image.new("RGBA", (8, 8), (10, 20, 30, 120)))  # no fully transparent background


def test_solidify_keeps_visible_pixels_opaque_and_background_transparent() -> None:
    glass = cutout_source()
    glass.putpixel((3, 3), (200, 40, 40, 80))

    alpha = solidify(glass).getchannel("A")

    assert alpha.getpixel((3, 3)) == 255 and alpha.getpixel((0, 0)) == 0


def test_source_opacity_keeps_partial_alpha_and_extends_it_one_pixel_into_the_background() -> None:
    glass = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    glass.paste(Image.new("RGBA", (4, 4), (90, 120, 200, 100)), (2, 2))

    opacity = source_opacity(glass, (80, 80))

    assert abs(opacity[40, 40] - 100 / 255) < 0.01  # inside the pane
    assert abs(opacity[15, 15] - 100 / 255) < 0.2   # the pixel just outside the pane takes its opacity
    assert opacity[1, 1] == 0.0                     # far background stays transparent


def test_key_colour_avoids_colours_present_in_the_object() -> None:
    magenta_object = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    magenta_object.paste(Image.new("RGBA", (4, 4), (250, 10, 250, 255)), (2, 2))
    cyan_object = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    cyan_object.paste(Image.new("RGBA", (4, 4), (10, 240, 240, 255)), (2, 2))

    assert choose_key_colour(magenta_object).name != "magenta"
    assert choose_key_colour(cyan_object).name != "cyan"
    assert choose_key_colour(cutout_source()).rgb in KEY_COLOURS.values()


def test_flatten_on_key_fills_transparency_with_the_key_colour_only() -> None:
    key = choose_key_colour(cutout_source())
    flat = flatten_on_key(cutout_source(), key)

    assert flat.mode == "RGB"
    assert flat.getpixel((0, 0)) == key.rgb
    assert flat.getpixel((3, 3)) == OBJECT_COLOUR


def test_cutout_prompt_names_the_key_and_asks_to_keep_every_shape_in_place() -> None:
    prompt = cutout_prompt("aster variant", KeyColour("cyan", KEY_COLOURS["cyan"]))

    assert "aster variant" in prompt and "cyan" in prompt and "#" in prompt
    assert "same size" in prompt and "fill the entire frame" not in prompt


def test_key_alpha_is_zero_on_the_key_one_on_the_object_and_partial_between() -> None:
    key = KEY_COLOURS["magenta"]
    image = Image.new("RGB", (3, 1))
    image.putpixel((0, 0), key)
    image.putpixel((1, 0), OBJECT_COLOUR)
    half = tuple((channel_key + channel_object) // 2 for channel_key, channel_object in zip(key, OBJECT_COLOUR, strict=True))
    image.putpixel((2, 0), half)

    alpha = key_alpha(image, key)

    assert alpha[0, 0] == 0.0 and alpha[0, 1] == 1.0
    assert 0.2 < alpha[0, 2] < 0.95


def test_extract_cutout_edge_pixels_take_the_object_colour_not_a_key_mix() -> None:
    key = KEY_COLOURS["magenta"]
    source = cutout_source(8, (0, 0, 5, 8))
    rendered = rendered_on_key(key, 64, (0, 0, 40, 64))
    half = tuple((channel_key + channel_object) // 2 for channel_key, channel_object in zip(key, OBJECT_COLOUR, strict=True))
    rendered.paste(Image.new("RGB", (1, 64), half), (40, 0))

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    rgb, alpha = extracted
    assert 0 < alpha.getpixel((40, 32)) < 255
    assert rgb.getpixel((40, 32)) == OBJECT_COLOUR


def test_extract_cutout_follows_the_drawn_contour_inside_the_source_silhouette() -> None:
    key = KEY_COLOURS["cyan"]
    source = cutout_source(8, (1, 1, 7, 7))
    # The model draws a smaller object than the source silhouette: its own contour must win at the edges.
    rendered = rendered_on_key(key, 64, (12, 12, 52, 52))

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    _, alpha = extracted
    assert alpha.getpixel((32, 32)) == 255
    assert alpha.getpixel((2, 2)) == 0
    assert alpha.getpixel((10, 32)) == 0


def test_extract_cutout_discards_content_drawn_far_outside_the_source_silhouette() -> None:
    key = KEY_COLOURS["cyan"]
    source = cutout_source(8, (0, 0, 3, 3))
    rendered = rendered_on_key(key, 64, (0, 0, 24, 24))
    rendered.paste(Image.new("RGB", (8, 8), OBJECT_COLOUR), (48, 48))  # small enough not to reject the drawing

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    _, alpha = extracted
    assert alpha.getpixel((12, 12)) == 255
    assert alpha.getpixel((52, 52)) == 0


def test_extract_cutout_falls_back_when_the_model_filled_the_object_with_background() -> None:
    key = KEY_COLOURS["cyan"]
    rendered = Image.new("RGB", (64, 64), key)

    assert extract_cutout(rendered, cutout_source(), key, (64, 64)) is None


def test_extract_cutout_fills_enclosed_key_specks_inside_the_source_silhouette_without_leaking_the_key() -> None:
    key = KEY_COLOURS["cyan"]
    source = cutout_source(8, (0, 0, 8, 6))
    rendered = rendered_on_key(key, 64, (0, 0, 64, 48))
    rendered.paste(Image.new("RGB", (8, 8), key), (28, 20))  # model painted a key-coloured speck inside

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    rgb, alpha = extracted
    assert alpha.getpixel((32, 24)) == 255
    leaked = np.linalg.norm(np.array(rgb.getpixel((32, 24)), dtype=float) - np.array(key, dtype=float))
    assert leaked > 150


def test_extract_cutout_keeps_holes_that_the_source_also_has() -> None:
    key = KEY_COLOURS["cyan"]
    source = cutout_source(8, (0, 0, 8, 8))
    source.paste(Image.new("RGBA", (2, 2), (0, 0, 0, 0)), (3, 3))  # a window through the block
    rendered = rendered_on_key(key, 64, (0, 0, 64, 64))
    rendered.paste(Image.new("RGB", (16, 16), key), (24, 24))

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    assert extracted[1].getpixel((32, 32)) == 0


def test_extract_cutout_does_not_pad_the_drawing_out_to_the_source_silhouette() -> None:
    key = KEY_COLOURS["cyan"]
    source = cutout_source(8, (0, 0, 8, 8))
    rendered = rendered_on_key(key, 64, (8, 8, 56, 56))

    extracted = extract_cutout(rendered, source, key, (64, 64))

    assert extracted is not None
    assert extracted[1].getpixel((3, 3)) == 0


@pytest.mark.parametrize("name", sorted(KEY_COLOURS))
def test_every_key_colour_is_fully_saturated(name: str) -> None:
    assert max(KEY_COLOURS[name]) == 255 and min(KEY_COLOURS[name]) == 0


def test_glow_around_the_object_is_removed_but_a_white_object_is_kept() -> None:
    key = KEY_COLOURS["cyan"]
    size = 160
    render = Image.new("RGB", (size, size), key)
    pixels = np.asarray(render).copy()
    yy, xx = np.indices((size, size))
    radius = np.hypot(yy - 80, xx - 80)
    # a pale halo that fades from white-ish cyan into the key, around a solid red disc
    halo = np.clip(1.0 - (radius - 38) / 30.0, 0.0, 1.0)[..., None]
    pixels = np.where(radius[..., None] < 68, (np.array(key) * (1 - 0.6 * halo) + 255 * 0.6 * halo), pixels)
    pixels[radius < 38] = OBJECT_COLOUR
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (8, 8), (*OBJECT_COLOUR, 255)), (4, 4))

    rgb, alpha = extract_cutout(Image.fromarray(pixels.astype(np.uint8)), frame, key, (size, size))
    alpha_pixels = np.asarray(alpha)

    assert alpha_pixels[80, 80] == 255
    assert alpha_pixels[80, 80 + 52] < 20  # inside the halo ring but outside the object

    white_frame = frame.copy()
    white_render = Image.new("RGB", (size, size), key)
    white_render.paste(Image.new("RGB", (70, 70), (255, 255, 255)), (45, 45))
    _, white_alpha = extract_cutout(white_render, white_frame, key, (size, size))
    assert np.asarray(white_alpha)[80, 80] == 255


def test_measured_background_replaces_a_slightly_off_key() -> None:
    key = KEY_COLOURS["magenta"]
    off_key = (225, 30, 225)
    render = Image.new("RGB", (80, 80), off_key)
    render.paste(Image.new("RGB", (30, 30), OBJECT_COLOUR), (25, 25))
    frame = cutout_source(size=8, object_box=(3, 3, 6, 6))

    _, alpha = extract_cutout(render, frame, key, (80, 80))

    assert np.asarray(alpha)[5, 5] == 0  # the drifted background is still fully removed


def test_key_tint_flags_a_drawing_that_shares_the_hue_of_the_key() -> None:
    cyan = KEY_COLOURS["cyan"]
    alpha = Image.new("L", (10, 10), 255)

    assert key_tint(Image.new("RGB", (10, 10), (20, 190, 180)), alpha, cyan) > 0.9
    assert key_tint(Image.new("RGB", (10, 10), (200, 60, 40)), alpha, cyan) == 0.0
    assert key_tint(Image.new("RGB", (10, 10), (20, 190, 180)), Image.new("L", (10, 10), 0), cyan) == 0.0


def test_alternative_key_avoids_the_colours_the_model_drew() -> None:
    source = cutout_source()  # red object: cyan ranks first
    assert rank_key_colours(np.array([OBJECT_COLOUR], dtype=np.float32))[0].name == "cyan"
    teal_drawing = Image.new("RGB", (64, 64), (0, 255, 255))
    teal_drawing.paste(Image.new("RGB", (40, 40), (30, 170, 150)), (10, 10))

    alternative = alternative_key_colour(source, teal_drawing, ("cyan",))

    assert alternative is not None and alternative.name == "magenta"
    assert alternative_key_colour(source, teal_drawing, ("cyan", "magenta", "green")) is None


def test_contour_jaggies_copied_from_the_source_are_rounded_off() -> None:
    key = KEY_COLOURS["cyan"]
    size = 1024
    pixels = np.asarray(Image.new("RGB", (size, size), key)).copy()
    pixels[200:800, 200:800] = OBJECT_COLOUR
    pixels[500:506, 170:200] = OBJECT_COLOUR  # a thin spike of a pixel stair sticking out of the edge
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (10, 10), (*OBJECT_COLOUR, 255)), (3, 3))

    _, alpha = extract_cutout(Image.fromarray(pixels), frame, key, (size, size))

    assert np.asarray(alpha)[503, 185] < 128  # the spike is smoothed away
    assert np.asarray(alpha)[500, 500] == 255  # the body is untouched


def test_small_key_hued_specks_inside_the_drawing_are_hidden() -> None:
    key = KEY_COLOURS["cyan"]
    size = 160
    pixels = np.asarray(Image.new("RGB", (size, size), key)).copy()
    pixels[30:130, 30:130] = (30, 90, 40)
    pixels[70:74, 70:74] = (0, 150, 130)  # leftover of the background tinting a dark area
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (10, 10), (30, 90, 40, 255)), (3, 3))

    _, alpha = extract_cutout(Image.fromarray(pixels), frame, key, (size, size))

    assert np.asarray(alpha)[72, 72] == 0
    assert np.asarray(alpha)[50, 50] == 255


def uv_sheet_source() -> Image.Image:
    """Two rectangular islands, like the unwrapped faces of a block model."""
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste(Image.new("RGBA", (6, 6), (*OBJECT_COLOUR, 255)), (1, 1))
    frame.paste(Image.new("RGBA", (6, 4), (*OBJECT_COLOUR, 255)), (9, 10))
    return frame


def plant_source() -> Image.Image:
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for x, y in [(8, y) for y in range(4, 16)] + [(7, 6), (6, 5), (9, 8), (10, 7), (11, 6), (7, 11), (6, 10)]:
        frame.putpixel((x, y), (*OBJECT_COLOUR, 255))
    return frame


def test_uv_sheets_are_told_apart_from_organic_cutouts() -> None:
    assert is_uv_sheet(uv_sheet_source())
    assert not is_uv_sheet(plant_source())


def test_mismatch_is_the_share_of_the_source_left_empty_by_the_drawing() -> None:
    frame = uv_sheet_source()
    full = frame.getchannel("A").resize((160, 160), Image.Resampling.NEAREST)
    only_first_island = Image.new("L", (160, 160), 0)
    only_first_island.paste(255, (10, 10, 70, 70))

    assert silhouette_mismatch(full, frame) == 0.0
    assert abs(silhouette_mismatch(only_first_island, frame) - 24 / 60) < 0.01


def test_drawing_that_leaves_the_source_layout_is_rejected() -> None:
    plant = plant_source()
    exact = plant.getchannel("A").resize((160, 160), Image.Resampling.NEAREST)

    assert not leaves_source_layout(exact, plant)
    assert leaves_source_layout(Image.new("L", (160, 160), 0), plant)
    assert leaves_source_layout(None, plant)


def test_paint_inside_a_hollow_outline_does_not_close_the_opening() -> None:
    # A jar drawn as a one-pixel outline: the model fills the inside with glass, the source keeps it open.
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    for position in range(4, 12):
        for x, y in ((position, 4), (position, 11), (4, position), (11, position)):
            frame.putpixel((x, y), (*OBJECT_COLOUR, 255))
    key = KEY_COLOURS["cyan"]
    rendered = Image.new("RGB", (320, 320), key)
    rendered.paste(OBJECT_COLOUR, (80, 80, 240, 240))
    rendered.paste(key, (126, 126, 194, 194))  # the glass thins out towards the middle

    extracted = extract_cutout(rendered, frame, key, (320, 320))

    assert extracted is not None
    alpha = np.asarray(extracted[1])
    assert alpha[90, 160] == 255  # the outline itself
    assert alpha[106, 160] < 64  # 0.3 source pixels inside the outline
    assert alpha[114, 114] == 0  # the inner corner stays a corner
    assert alpha[160, 160] == 0


def test_dense_surfaces_and_uv_sheets_keep_the_source_outline() -> None:
    # Leaves: an opaque surface with a few scattered openings that the model cannot place where the source has them.
    leaves = Image.new("RGBA", (16, 16), (*OBJECT_COLOUR, 255))
    for x, y in [(1, 0), (4, 1), (3, 2), (8, 4), (9, 4), (8, 5), (1, 8), (12, 11), (13, 13), (0, 15)]:
        leaves.putpixel((x, y), (0, 0, 0, 0))

    assert keeps_source_outline(leaves)
    assert keeps_source_outline(uv_sheet_source())
    assert not keeps_source_outline(plant_source())


def test_edge_colours_never_carry_the_mix_of_drawing_and_key() -> None:
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.paste((*OBJECT_COLOUR, 255), (4, 4, 12, 12))
    key = KEY_COLOURS["cyan"]
    mixed = tuple((a + b) // 2 for a, b in zip(OBJECT_COLOUR, key, strict=True))
    rendered = Image.new("RGB", (320, 320), key)
    rendered.paste(mixed, (80, 80, 240, 240))  # antialiased rim, half drawing and half key
    rendered.paste(OBJECT_COLOUR, (81, 81, 239, 239))

    extracted = extract_cutout(rendered, frame, key, (320, 320))

    assert extracted is not None
    rim = np.asarray(extracted[0])[80, 160].astype(int)
    assert np.abs(rim - np.array(OBJECT_COLOUR)).max() <= 8


def test_drawing_that_spills_far_beyond_the_source_is_rejected() -> None:
    # The model drew one large object over a sparse plant; clipping it to the silhouette would leave fragments.
    plant = plant_source()
    key = KEY_COLOURS["cyan"]
    rendered = Image.new("RGB", (320, 320), key)
    rendered.paste(OBJECT_COLOUR, (40, 40, 280, 280))

    assert extract_cutout(rendered, plant, key, (320, 320)) is None
