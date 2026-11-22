"""Undo an exact integer enlargement of pixel art, so the model sees the art at its native resolution.

Many mods ship a second, larger copy of an icon that is just the 16 px art enlarged by nearest neighbour (``skullcrusher``
at 16 px and ``skullcrusher64`` at 64 px: every pixel a 4 x 4 block). Given the enlarged copy, Qwen-Image-2.1 keeps the
blocks as a grid in the background and redraws only the object on top (a skull pirate over a mosaic); given the 16 px
art it paints the whole picture. The output size does not depend on the source size (the long side is the target
resolution), so the native image carries exactly the same information and the same alpha.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

# Art is never reduced below the usual icon size: a 16 px sprite with large flat areas must not be taken for 8 px art.
MIN_NATIVE_SIDE = 16


def enlargement_factor(frame: Image.Image) -> int:
    """Largest ``n`` such that ``frame`` is exactly an n-times nearest-neighbour enlargement (1 when it is not)."""
    pixels = np.asarray(frame.convert("RGBA"))
    height, width = pixels.shape[:2]
    if (pixels == pixels[0, 0]).all():
        return 1  # a flat image is an enlargement of nothing in particular
    for factor in range(min(width, height) // MIN_NATIVE_SIDE, 1, -1):
        if width % factor or height % factor:
            continue
        small = pixels[::factor, ::factor]
        if np.array_equal(np.repeat(np.repeat(small, factor, axis=0), factor, axis=1), pixels):
            return factor
    return 1


def native_resolution_frames(frames: list[Image.Image]) -> list[Image.Image]:
    """``frames`` reduced by the enlargement factor they all share (the frames themselves when there is none).

    One factor is used for every frame of an animation, so the frames stay mutually consistent.
    """
    factor = math.gcd(*(enlargement_factor(frame) for frame in frames)) if frames else 1
    if factor <= 1:
        return frames
    return [frame.resize((frame.width // factor, frame.height // factor), Image.Resampling.NEAREST) for frame in frames]
