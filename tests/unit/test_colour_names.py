import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from colour_names import dominant_colour_name


def book(cover: tuple[int, int, int]) -> Image.Image:
    """A cover with white pages and a small red ribbon on transparency."""
    image = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    image.paste((*cover, 255), (2, 2, 14, 10))
    image.paste((240, 240, 235, 255), (2, 10, 14, 13))
    image.paste((200, 30, 30, 255), (8, 8, 10, 15))
    return image


def test_names_the_cover_colour_ignoring_the_pages_and_the_transparency() -> None:
    assert dominant_colour_name(book((110, 40, 150))) == "purple"
    assert dominant_colour_name(book((60, 110, 170))) == "blue"
    assert dominant_colour_name(book((220, 130, 30))) == "orange"
    assert dominant_colour_name(book((120, 80, 40))) == "brown"
    assert dominant_colour_name(book((90, 92, 98))) == "grey"


def test_an_empty_image_has_no_colour_name() -> None:
    assert dominant_colour_name(Image.new("RGBA", (8, 8), (0, 0, 0, 0))) is None


def test_dark_saturated_covers_keep_their_hue() -> None:
    assert dominant_colour_name(book((50, 25, 70))) == "purple"  # the vanilla enchanted book's dark purple
    assert dominant_colour_name(book((120, 30, 110))) == "purple"  # magenta reads as purple, not pink
    assert dominant_colour_name(book((20, 20, 22))) == "black"
