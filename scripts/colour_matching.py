"""Global colour correction of a drawing towards its source, with no spatial blending.

A per-pixel anchor (blending a blurred source into the drawing) fixes hue drift but smears small bright details onto
their neighbours and across region boundaries. Matching the mean and spread of each Lab channel over the visible pixels
moves the whole drawing back to the source's palette (an orange cat drawn red, an iron minecart drawn wooden) and
keeps every edge the model drew.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Avoids dividing by a flat channel's zero spread.
MIN_SPREAD = 1e-3


def match_colour_statistics(drawing: Image.Image, source: Image.Image) -> Image.Image:
    """``drawing`` (RGB) with each Lab channel's mean and spread over the source's visible pixels set to the source's.

    Parameters
    ----------
    drawing : PIL.Image.Image
        The model's drawing at the target size.
    source : PIL.Image.Image
        The low-resolution source; its alpha decides which pixels are measured.

    Returns
    -------
    PIL.Image.Image
        RGB drawing in the source's colours; unchanged when the source has no visible pixel.
    """
    size = drawing.size
    source_rgba = source.convert("RGBA")
    visible = np.asarray(source_rgba.getchannel("A").resize(size, Image.Resampling.NEAREST)) > 0
    if not visible.any():
        return drawing.convert("RGB")
    reference = np.asarray(source_rgba.convert("RGB").resize(size, Image.Resampling.NEAREST))
    drawn = cv2.cvtColor(np.asarray(drawing.convert("RGB")), cv2.COLOR_RGB2LAB).astype(np.float32)
    target = cv2.cvtColor(reference, cv2.COLOR_RGB2LAB).astype(np.float32)
    matched = np.empty_like(drawn)
    for channel in range(3):
        values, wanted = drawn[..., channel][visible], target[..., channel][visible]
        spread = (wanted.std() + MIN_SPREAD) / (values.std() + MIN_SPREAD)
        matched[..., channel] = (drawn[..., channel] - values.mean()) * spread + wanted.mean()
    rgb = cv2.cvtColor(np.clip(np.rint(matched), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb, mode="RGB")
