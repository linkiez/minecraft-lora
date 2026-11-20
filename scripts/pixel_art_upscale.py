"""Enlarge pixel art (GUI sprites, structural textures) with Scale2x so edges stay crisp and diagonals turn smooth.

A plain interpolated enlargement blurs a 16 px icon's outline and a quantise-and-blur vectorisation rounds small icons
into blobs. Scale2x (EPX) doubles an image by copying, into each quarter of a pixel, the neighbour that continues a
diagonal edge; straight edges, flat areas and the corners of rectangles stay exactly as they are. It is repeated until
the image reaches the target size, and a final resample down to the exact size covers non power-of-two scales.
Colours are compared on all four RGBA channels, so the transparency follows the same smoothed outline.
"""

from __future__ import annotations

import numpy as np
from PIL import Image


def _same(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.all(first == second, axis=-1)


def scale2x(image: Image.Image) -> Image.Image:
    """One Scale2x (EPX) pass: an RGBA image twice as wide and tall.

    Parameters
    ----------
    image : PIL.Image.Image
        Pixel art in any mode; it is processed as RGBA.

    Returns
    -------
    PIL.Image.Image
        RGBA image of twice the size.
    """
    pixels = np.asarray(image.convert("RGBA"))
    padded = np.pad(pixels, ((1, 1), (1, 1), (0, 0)), mode="edge")
    centre = pixels
    above, below = padded[:-2, 1:-1], padded[2:, 1:-1]
    left, right = padded[1:-1, :-2], padded[1:-1, 2:]

    def pick(condition: np.ndarray, neighbour: np.ndarray) -> np.ndarray:
        return np.where(condition[..., None], neighbour, centre)

    above_left, above_right = padded[:-2, :-2], padded[:-2, 2:]
    below_left, below_right = padded[2:, :-2], padded[2:, 2:]
    # A quarter is filled only where the diagonal edge goes on past this pixel; a lone corner (a rectangle's, a UV
    # island's, a button frame's) has no continuation and stays square.
    rising = _same(above_right, centre) | _same(below_left, centre)
    falling = _same(above_left, centre) | _same(below_right, centre)
    top_left = pick(_same(left, above) & ~_same(left, below) & ~_same(above, right) & rising, above)
    top_right = pick(_same(above, right) & ~_same(above, left) & ~_same(right, below) & falling, right)
    bottom_left = pick(_same(below, left) & ~_same(below, right) & ~_same(left, above) & falling, left)
    bottom_right = pick(_same(right, below) & ~_same(right, above) & ~_same(below, left) & rising, below)
    height, width = centre.shape[:2]
    doubled = np.empty((height * 2, width * 2, 4), dtype=centre.dtype)
    doubled[0::2, 0::2], doubled[0::2, 1::2] = top_left, top_right
    doubled[1::2, 0::2], doubled[1::2, 1::2] = bottom_left, bottom_right
    return Image.fromarray(doubled, mode="RGBA")


def pixel_art_upscale(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """``image`` enlarged to ``size`` with repeated Scale2x passes, then resampled to the exact size.

    Parameters
    ----------
    image : PIL.Image.Image
        Pixel art source.
    size : tuple[int, int]
        Target (width, height).

    Returns
    -------
    PIL.Image.Image
        RGBA image of exactly ``size``.
    """
    enlarged = image.convert("RGBA")
    while enlarged.width < size[0] or enlarged.height < size[1]:
        enlarged = scale2x(enlarged)
    if enlarged.size != size:
        enlarged = enlarged.resize(size, Image.Resampling.LANCZOS)
    return enlarged
