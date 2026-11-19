"""Detect patches of copied pixel art in a model drawing.

Qwen-Image-2.1 sometimes reproduces the source's pixel grid inside part of an otherwise painted drawing (a gem or a
glass bubble filled with square cells). Such a patch is dense in short horizontal and vertical step edges in the same
neighbourhood; painted contours are curved or diagonal, and straight outlines are long. The score is the highest local
density of short edges present in both directions, so one pixelated patch is enough to raise it.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Above this score a drawing is redrawn on another seed (the lower-scoring drawing is kept). Chosen on generated icons:
# clean ones score 0.013-0.040, ones with a visible pixel patch 0.031-0.094; a false alarm only costs one extra render.
MOSAIC_LIMIT = 0.030
REFERENCE_SIZE = 1024
EDGE_STRENGTH = 40.0
AXIS_TOLERANCE = 0.2  # cross-gradient / main-gradient below this counts as a horizontal or vertical edge
SHORT_RUN = (8, 72)  # edge runs (px at 1024) between these lengths are cell sides, longer ones are outlines
WINDOW = 160
OUTLINE_MARGIN = 15
OPAQUE = 128


def _short_runs(edges: np.ndarray, vertical: bool, shortest: int, longest: int) -> np.ndarray:
    def line(length: int) -> np.ndarray:
        return np.ones((length, 1) if vertical else (1, length), np.uint8)

    at_least_short = cv2.morphologyEx(edges, cv2.MORPH_OPEN, line(shortest))
    long_runs = cv2.morphologyEx(edges, cv2.MORPH_OPEN, line(longest))
    return (at_least_short & (1 - long_runs)).astype(np.float32)


def mosaic_score(drawing: Image.Image) -> float:
    """Highest local density of short horizontal-and-vertical step edges inside the opaque part of ``drawing``.

    Parameters
    ----------
    drawing : PIL.Image.Image
        The model's drawing, RGBA or RGB, at any size.

    Returns
    -------
    float
        0 for a painted drawing; above ``MOSAIC_LIMIT`` when part of it looks like enlarged pixel art.
    """
    rgba = drawing.convert("RGBA")
    scale = rgba.width / REFERENCE_SIZE

    def px(value: float) -> int:
        return max(1, int(round(value * scale)))

    opaque = (np.asarray(rgba.getchannel("A")) > OPAQUE).astype(np.uint8)
    inside = cv2.erode(opaque, np.ones((px(OUTLINE_MARGIN), px(OUTLINE_MARGIN)), np.uint8)) > 0
    grey = cv2.cvtColor(np.asarray(rgba.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = np.abs(cv2.Sobel(grey, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(grey, cv2.CV_32F, 0, 1, ksize=3))
    vertical = ((gx > EDGE_STRENGTH) & (gy < AXIS_TOLERANCE * gx) & inside).astype(np.uint8)
    horizontal = ((gy > EDGE_STRENGTH) & (gx < AXIS_TOLERANCE * gy) & inside).astype(np.uint8)
    shortest, longest = px(SHORT_RUN[0]), px(SHORT_RUN[1])
    window = (px(WINDOW), px(WINDOW))
    vertical_density = cv2.blur(_short_runs(vertical, True, shortest, longest), window)
    horizontal_density = cv2.blur(_short_runs(horizontal, False, shortest, longest), window)
    return float(np.max(np.minimum(vertical_density, horizontal_density)))

