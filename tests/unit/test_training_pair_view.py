import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from purebdcraft_creative import prompt_for
from qwen_cutout_keying import KEY_COLOURS
from training_pair_view import inference_view, target_scale

RED = (200, 40, 40, 255)


def cutout(size: int) -> Image.Image:
    """Red L shape on transparency (not a rectangle, so it is not taken for a UV sheet)."""
    frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    unit = size // 16
    frame.paste(RED, (4 * unit, 2 * unit, 12 * unit, 14 * unit))
    frame.paste((0, 0, 0, 0), (4 * unit, 2 * unit, 8 * unit, 8 * unit))
    return frame


def test_target_scale_is_target_width_over_control_width() -> None:
    assert target_scale(Image.new("RGBA", (16, 16)), Image.new("RGBA", (128, 128))) == 8.0
    assert target_scale(Image.new("RGBA", (32, 32)), Image.new("RGBA", (32, 32))) == 1.0


def test_item_cutout_pair_is_flattened_on_one_key_with_the_cutout_prompt() -> None:
    path = Path("assets/mod/textures/item/ruby_tool.png")

    view = inference_view(path, cutout(16), cutout(256))

    corner_control = view.control.convert("RGB").getpixel((0, 0))
    corner_target = view.target.convert("RGB").getpixel((0, 0))
    assert corner_control == corner_target and corner_control in KEY_COLOURS.values()
    assert view.target.getpixel((160, 200))[:3] == RED[:3]
    assert "ruby tool" in view.caption and "background is one flat solid" in view.caption


def test_dense_block_pair_is_flattened_on_the_control_material_colour_with_the_block_prompt() -> None:
    path = Path("assets/mod/textures/block/oak_leaves.png")
    control = Image.new("RGBA", (16, 16), RED)
    control.putpixel((3, 3), (0, 0, 0, 0))
    target = Image.new("RGBA", (128, 128), RED)
    target.paste((0, 0, 0, 0), (24, 24, 32, 32))

    view = inference_view(path, control, target)

    assert view.control.convert("RGB").getpixel((3, 3)) == RED[:3]
    assert view.target.convert("RGB").getpixel((28, 28)) == RED[:3]
    assert view.caption == prompt_for(path)


def test_opaque_pair_keeps_its_pixels_and_uses_the_category_prompt() -> None:
    path = Path("assets/mod/textures/block/stone.png")
    control = Image.new("RGBA", (16, 16), (90, 90, 90, 255))
    target = Image.new("RGBA", (64, 64), (120, 120, 120, 255))

    view = inference_view(path, control, target)

    assert np.array_equal(np.asarray(view.target.convert("RGB")), np.asarray(target.convert("RGB")))
    assert view.caption == prompt_for(path)


def test_palette_images_with_transparency_are_treated_as_cutouts() -> None:
    path = Path("assets/mod/textures/item/scroll.png")

    view = inference_view(path, cutout(16).convert("P"), cutout(128).convert("P"))

    assert view.control.convert("RGB").getpixel((0, 0)) in KEY_COLOURS.values()


def test_native_alpha_view_keeps_rgba_cutouts_with_the_qwen21_rgba_prompt() -> None:
    from qwen21_renderer import qwen21_prompt
    from training_pair_view import native_alpha_view

    path = Path("assets/mod/textures/item/ruby_tool.png")

    view = native_alpha_view(path, cutout(16), cutout(256))

    assert view.control.mode == "RGBA" and view.control.getpixel((0, 0))[3] == 0
    assert view.target.mode == "RGBA" and view.target.getpixel((0, 0))[3] == 0
    assert view.caption == qwen21_prompt(path, transparent=True)


def test_native_alpha_view_flattens_dense_blocks_like_the_batch_and_says_opaque() -> None:
    from qwen21_renderer import qwen21_prompt
    from training_pair_view import native_alpha_view

    path = Path("assets/mod/textures/block/oak_leaves.png")
    control = Image.new("RGBA", (16, 16), RED)
    control.putpixel((3, 3), (0, 0, 0, 0))
    target = Image.new("RGBA", (128, 128), RED)
    target.paste((0, 0, 0, 0), (24, 24, 32, 32))

    view = native_alpha_view(path, control, target)

    assert view.control.getpixel((3, 3)) == RED and view.target.getpixel((28, 28)) == RED
    assert view.caption == qwen21_prompt(path, transparent=False)
