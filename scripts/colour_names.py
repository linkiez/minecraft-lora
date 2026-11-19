"""Name the dominant colour of a texture in plain words, for prompts that must state it.

Qwen-Image-2.1 redraws some objects in their stereotypical colour (an enchanted book in brown leather whatever the
source shows); naming the colour in the prompt keeps it. Near-white pixels (pages, highlights) are ignored.
"""

from __future__ import annotations

import colorsys
from collections import Counter

import numpy as np
from PIL import Image

OPAQUE = 128
MAX_GREY_SATURATION = 0.18
MIN_WHITE_VALUE = 0.82
MAX_BLACK_VALUE = 0.22
# A saturated colour reads as black only this dark (the vanilla enchanted book purple is about 0.27).
MAX_SATURATED_BLACK_VALUE = 0.12
# Orange hues this dark read as brown.
MAX_BROWN_VALUE = 0.62
# Upper hue bound (degrees) of each name; red wraps around 360.
HUE_NAMES = ((15, "red"), (45, "orange"), (70, "yellow"), (165, "green"), (195, "cyan"), (255, "blue"),
             (320, "purple"), (345, "pink"), (360, "red"))


def colour_name(red: int, green: int, blue: int) -> str | None:
    """Plain name of one colour, or None for near-white."""
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    if saturation < MAX_GREY_SATURATION:
        if value >= MIN_WHITE_VALUE:
            return None
        return "black" if value <= MAX_BLACK_VALUE else "grey"
    if value <= MAX_SATURATED_BLACK_VALUE:
        return "black"
    degrees = hue * 360
    name = next(label for bound, label in HUE_NAMES if degrees < bound)
    if name in ("orange", "red") and value <= MAX_BROWN_VALUE and 10 <= degrees < 45:
        return "brown"
    return name


def dominant_colour_name(image: Image.Image) -> str | None:
    """Most frequent colour name among the opaque, non-white pixels of ``image`` (None when there are none)."""
    pixels = np.asarray(image.convert("RGBA")).reshape(-1, 4)
    colours, frequency = np.unique(pixels[pixels[:, 3] >= OPAQUE][:, :3], axis=0, return_counts=True)
    counts: Counter[str] = Counter()
    for (red, green, blue), times in zip(colours.tolist(), frequency.tolist(), strict=True):
        name = colour_name(red, green, blue)
        if name is not None:
            counts[name] += times
    return counts.most_common(1)[0][0] if counts else None
