import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from layout_registration import register_to_reference

SIZE = 512


def layout() -> Image.Image:
    """Opaque atlas: a smooth grey ground with a few bright and dark blocks, so edges exist at several places."""
    rng = np.random.default_rng(7)
    canvas = np.full((SIZE, SIZE, 3), 120, dtype=np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, SIZE - 80, 2)
        w, h = rng.integers(20, 80, 2)
        canvas[y : y + h, x : x + w] = rng.integers(20, 240, 3)
    return Image.fromarray(canvas)


def squeeze(image: Image.Image, scale_x: float, shift_x: float) -> Image.Image:
    """What the model does: content narrower than the canvas and moved sideways (position x lands on scale*x + shift)."""
    matrix = np.array([[scale_x, 0, shift_x * SIZE], [0, 1, 0]], dtype=np.float32)
    warped = cv2.warpAffine(np.asarray(image), matrix, (SIZE, SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped)


def error(first: Image.Image, second: Image.Image) -> float:
    return float(np.abs(np.asarray(first, dtype=np.float32) - np.asarray(second, dtype=np.float32)).mean())


def test_content_squeezed_to_the_left_is_put_back_over_the_reference() -> None:
    reference = layout()
    drawing = squeeze(reference, 0.96, -0.03)

    registered = register_to_reference(drawing, reference)

    assert error(drawing, reference) > 10
    assert error(registered, reference) < error(drawing, reference) / 3


def test_an_aligned_drawing_is_left_alone() -> None:
    reference = layout()

    registered = register_to_reference(reference.copy(), reference)

    assert error(registered, reference) < 1


def test_a_flat_drawing_has_nothing_to_register_and_is_returned_unchanged() -> None:
    reference = layout()
    flat = Image.new("RGB", (SIZE, SIZE), (90, 90, 90))

    assert register_to_reference(flat, reference).tobytes() == flat.tobytes()


def test_an_implausible_match_is_not_applied() -> None:
    reference = layout()
    unrelated = Image.fromarray(np.random.default_rng(1).integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8))

    assert error(register_to_reference(unrelated, reference), unrelated) == 0


def test_drawing_keeps_its_own_size_when_the_reference_is_smaller() -> None:
    reference = layout().resize((128, 128), Image.Resampling.NEAREST)
    drawing = squeeze(layout(), 0.97, -0.03)

    assert register_to_reference(drawing, reference).size == drawing.size


def test_a_transparent_block_sheet_is_aligned_but_an_opaque_tile_is_left_to_tile() -> None:
    from qwen_texture_processing import align_to_conditioning

    reference = layout()
    squeezed = squeeze(reference, 0.94, -0.04)
    sheet = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    sheet.paste((10, 10, 10, 255), (0, 0, 8, 16))
    tile = Image.new("RGBA", (16, 16), (10, 10, 10, 255))

    assert error(align_to_conditioning(squeezed, reference, sheet), reference) < error(squeezed, reference) / 3
    assert align_to_conditioning(squeezed, reference, tile).tobytes() == squeezed.tobytes()  # a warp would break the seams


def test_a_drawing_with_alpha_is_warped_as_a_whole_and_keeps_its_transparency() -> None:
    reference = layout()
    ground = np.asarray(reference.convert("RGB"))
    alpha = np.zeros((SIZE, SIZE), dtype=np.uint8)
    alpha[:, : SIZE * 3 // 4] = 255  # opaque on the left three quarters only
    drawing = squeeze(Image.fromarray(np.dstack([ground, alpha]), mode="RGBA"), 0.96, -0.03)

    registered = register_to_reference(drawing, reference)

    assert registered.mode == "RGBA"
    expected = np.asarray(reference.convert("RGB"), dtype=np.float32)
    assert np.abs(np.asarray(registered.convert("RGB"), dtype=np.float32) - expected).mean() < 5
    assert np.asarray(registered.getchannel("A"))[SIZE // 2, SIZE - 8] == 0  # no mirrored ghost of the object at the edge


def test_a_drawing_that_fills_the_canvas_stays_opaque_at_the_edge_the_warp_uncovers() -> None:
    reference = layout()
    ground = np.asarray(reference.convert("RGB"))
    opaque = np.dstack([ground, np.full((SIZE, SIZE), 255, dtype=np.uint8)])
    drawing = squeeze(Image.fromarray(opaque, mode="RGBA"), 0.96, -0.03)  # content shifted left: the warp opens a strip

    alpha = np.asarray(register_to_reference(drawing, reference).getchannel("A"))

    assert alpha.min() == 255  # a hole at the edge would show as a transparent strip in the game


def test_shear_is_dropped_from_the_fit_but_the_centre_keeps_its_mapping() -> None:
    from layout_registration import _without_shear

    fitted = np.array([[0.96, 0.022, -20.0], [0.015, 0.976, 4.5]], dtype=np.float32)
    work = (512, 512)
    centre = np.array([256, 256, 1], dtype=np.float32)

    kept = _without_shear(fitted, work)

    assert kept[0, 1] == 0 and kept[1, 0] == 0
    assert np.allclose(kept @ centre, fitted @ centre, atol=1e-3)
