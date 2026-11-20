import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from pixel_art_upscale import pixel_art_upscale, scale2x

BLACK, WHITE = (0, 0, 0, 255), (255, 255, 255, 255)


def test_scale2x_fills_the_inner_corner_of_a_diagonal_step() -> None:
    staircase = Image.new("RGBA", (3, 3), WHITE)
    for index in range(3):
        staircase.putpixel((index, index), BLACK)

    doubled = scale2x(staircase)

    assert doubled.size == (6, 6)
    assert doubled.getpixel((2, 1)) == BLACK  # bottom-left quarter of the white pixel right of the first step
    assert doubled.getpixel((5, 0)) == WHITE  # far from the line nothing changes


def test_straight_edges_and_binary_alpha_stay_crisp_at_a_power_of_two_scale() -> None:
    icon = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    icon.paste((200, 40, 40, 255), (4, 4, 12, 12))

    enlarged = pixel_art_upscale(icon, (1024, 1024))

    alpha = np.asarray(enlarged.getchannel("A"))
    assert enlarged.size == (1024, 1024)
    assert set(np.unique(alpha)) == {0, 255}
    assert np.array_equal(alpha[32::64, 32::64], np.asarray(icon.getchannel("A")))  # every source pixel's centre


def test_any_target_size_is_reached() -> None:
    sheet = Image.new("RGBA", (120, 138), (90, 120, 160, 255))

    assert pixel_art_upscale(sheet, (890, 1024)).size == (890, 1024)


def test_the_corners_of_a_rectangle_stay_square() -> None:
    icon = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    icon.paste((200, 40, 40, 255), (4, 4, 12, 12))

    alpha = np.asarray(pixel_art_upscale(icon, (1024, 1024)).getchannel("A"))

    assert np.array_equal(alpha, np.asarray(icon.getchannel("A").resize((1024, 1024), Image.Resampling.NEAREST)))


def test_a_staircase_edge_is_still_smoothed() -> None:
    triangle = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
    for row in range(8):
        for column in range(row + 1):
            triangle.putpixel((column, row), BLACK)

    alpha = np.asarray(pixel_art_upscale(triangle, (64, 64)).getchannel("A"))
    nearest = np.asarray(triangle.getchannel("A").resize((64, 64), Image.Resampling.NEAREST))

    assert (alpha != nearest).sum() > 0  # the steps were filled in
