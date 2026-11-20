"""Put a model drawing of an atlas back over the source layout.

Qwen-Image-2.1 keeps an atlas's layout but not its geometry: the drawing comes back a few percent narrower than the
canvas and moved sideways (measured on armour atlases: 2 to 5 % narrower, about 3 % to the left). The source alpha is
applied afterwards, so the paint then lands on the wrong islands: the artwork sits left of its UV islands and a margin
opens on the right. The drawing is registered to the source with an affine alignment of their edge maps.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Edge maps are compared at this long side; the transform is rescaled to the drawing's size afterwards.
WORKING_SIDE = 512
# Coarse to fine: a wide blur gives a large basin of attraction when the layout has few edges, a narrow one precision.
EDGE_BLURS = (12.0, 6.0, 3.0, 1.5)
# (iterations, epsilon) pairs tried in turn: ECC sometimes stops with an error on a tight epsilon it would meet loosely.
CONVERGENCE = ((300, 1e-6), (100, 1e-3))
# A correlation below this means the two edge maps do not show the same layout; the drawing is left as it is.
MIN_CORRELATION = 0.6
# Model drift is a few percent; a larger transform is a wrong match.
MAX_SCALE_ERROR = 0.12
MAX_SHIFT = 0.12
MAX_SHEAR = 0.03


def _edge_magnitude(image: Image.Image, size: tuple[int, int], resample: Image.Resampling) -> np.ndarray:
    grey = np.asarray(image.convert("L").resize(size, resample), dtype=np.float32)
    magnitude = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    if float(magnitude.max()) <= 0:
        raise ValueError("no edges to register")
    return magnitude


def _blurred(magnitude: np.ndarray, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(magnitude, (0, 0), sigma)
    return blurred / float(blurred.max())


def _plausible(matrix: np.ndarray) -> bool:
    return (
        abs(matrix[0, 0] - 1) <= MAX_SCALE_ERROR
        and abs(matrix[1, 1] - 1) <= MAX_SCALE_ERROR
        and abs(matrix[0, 1]) <= MAX_SHEAR
        and abs(matrix[1, 0]) <= MAX_SHEAR
        and abs(matrix[0, 2]) <= MAX_SHIFT
        and abs(matrix[1, 2]) <= MAX_SHIFT
    )


def register_to_reference(drawing: Image.Image, reference: Image.Image) -> Image.Image:
    """``drawing`` warped so that its edges line up with the edges of ``reference``.

    Parameters
    ----------
    drawing : PIL.Image.Image
        The model's drawing, RGB, at the target size.
    reference : PIL.Image.Image
        The opaque source atlas, at any size; only its layout is used.

    Returns
    -------
    PIL.Image.Image
        RGB image of the drawing's size. The drawing itself comes back when the layouts cannot be matched (flat
        image, no convincing correlation, or an implausibly large transform).
    """
    scale = min(1.0, WORKING_SIDE / max(drawing.size))  # never upsampled: it only blurs the edges the fit relies on
    work = (max(1, round(drawing.width * scale)), max(1, round(drawing.height * scale)))
    matrix = np.eye(2, 3, dtype=np.float32)
    try:
        template = _edge_magnitude(reference, work, Image.Resampling.NEAREST)
        moving = _edge_magnitude(drawing, work, Image.Resampling.BILINEAR)
    except ValueError:
        return drawing
    correlation = 0.0
    for sigma in EDGE_BLURS:
        for iterations, epsilon in CONVERGENCE:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, epsilon)
            try:
                correlation, matrix = cv2.findTransformECC(
                    _blurred(template, sigma), _blurred(moving, sigma), matrix.copy(), cv2.MOTION_AFFINE, criteria, None, 5
                )
                break
            except cv2.error:  # not converged; try looser, else the next finer level starts from the last good matrix
                continue
    # The translation is in working pixels; as a fraction of the size it holds at any resolution.
    matrix[:, 2] /= np.array(work, dtype=np.float32)
    if correlation < MIN_CORRELATION or not _plausible(matrix):
        return drawing
    full = matrix.copy()
    full[:, 2] *= np.array(drawing.size, dtype=np.float32)
    # findTransformECC maps template coordinates to the moving image, so it is the inverse map of the warp. The strip the
    # warp uncovers at an edge is filled by mirroring: replicating the last pixel would smear it into streaks.
    pixels = cv2.warpAffine(
        np.asarray(drawing.convert("RGB")), full, drawing.size,
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101,
    )
    return Image.fromarray(pixels)
