"""Put a model drawing back over the source layout.

Qwen-Image-2.1 keeps an atlas's layout but not its geometry: the drawing comes back a few percent narrower than the
canvas and moved sideways (measured on armour atlases: 2 to 5 % narrower, about 3 % to the left; the Nomos upscaler in
front of it is exact, so it is the model). The source alpha is applied afterwards, so the paint then lands on the wrong islands: the artwork sits left of its UV islands and a margin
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
# A correlation below this means the two edge maps do not show the same layout; that level's fit is not used.
MIN_CORRELATION = 0.6
# Model drift is a few percent; a larger transform is a wrong match.
MAX_SCALE_ERROR = 0.12
MAX_SHIFT = 0.12
# A drawing already this close to the layout is not resampled: warping would soften it for nothing.
NEGLIGIBLE_SCALE = 0.004
NEGLIGIBLE_SHIFT = 0.002


# Transparent pixels are compared as this grey, so a silhouette is an edge of its own and the colour hidden under
# transparency (arbitrary in a model drawing) does not matter.
BACKDROP = (128, 128, 128)


def _flatten(image: Image.Image) -> Image.Image:
    if "A" not in image.getbands():
        return image.convert("RGB")
    flat = Image.new("RGBA", image.size, (*BACKDROP, 255))
    flat.alpha_composite(image.convert("RGBA"))
    return flat.convert("RGB")


def _edge_magnitude(image: Image.Image, size: tuple[int, int], resample: Image.Resampling) -> np.ndarray:
    grey = np.asarray(_flatten(image).convert("L").resize(size, resample), dtype=np.float32)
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
        and abs(matrix[0, 2]) <= MAX_SHIFT
        and abs(matrix[1, 2]) <= MAX_SHIFT
    )


def _without_shear(matrix: np.ndarray, work: tuple[int, int]) -> np.ndarray:
    """``matrix`` reduced to scale and translation, mapping the centre of the image exactly as before.

    The model's drift is axis-aligned (measured scale 0.94-1.00 and shift on x, almost none on y). The off-diagonal
    terms the fit returns are noise from redrawn detail, and applied they tilt the whole drawing.
    """
    centre = np.array([work[0] / 2, work[1] / 2], dtype=np.float32)
    straight = np.diag(np.diag(matrix[:, :2])).astype(np.float32)
    kept = np.empty_like(matrix)
    kept[:, :2] = straight
    kept[:, 2] = matrix[:, :2] @ centre + matrix[:, 2] - straight @ centre
    return kept


def register_to_reference(drawing: Image.Image, reference: Image.Image) -> Image.Image:
    """``drawing`` warped so that its edges line up with the edges of ``reference``.

    Parameters
    ----------
    drawing : PIL.Image.Image
        The model's drawing, RGB or RGBA.
    reference : PIL.Image.Image
        What the model was shown (or the source), at any size; only its layout is used.

    Returns
    -------
    PIL.Image.Image
        Image of the drawing's size and mode. The drawing itself comes back when the layouts cannot be matched (flat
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
    # Coarse to fine, keeping the finest level that still correlates: a redrawn texture has fine detail the source does
    # not, so the narrow blurs correlate poorly even when the layout (what the fit is for) matches well.
    accepted: np.ndarray | None = None
    for sigma in EDGE_BLURS:
        for iterations, epsilon in CONVERGENCE:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, epsilon)
            try:
                correlation, candidate = cv2.findTransformECC(
                    _blurred(template, sigma), _blurred(moving, sigma), matrix.copy(), cv2.MOTION_AFFINE, criteria, None, 5
                )
                break
            except cv2.error:  # not converged; try looser, else the next finer level starts from the last good matrix
                continue
        else:
            continue
        if correlation < MIN_CORRELATION:
            break
        matrix = accepted = candidate
    if accepted is None:
        return drawing
    matrix = _without_shear(accepted, work)
    # The translation is in working pixels; as a fraction of the size it holds at any resolution.
    matrix[:, 2] /= np.array(work, dtype=np.float32)
    if not _plausible(matrix):
        return drawing
    if (
        abs(matrix[0, 0] - 1) < NEGLIGIBLE_SCALE
        and abs(matrix[1, 1] - 1) < NEGLIGIBLE_SCALE
        and np.abs(matrix[:, 2]).max() < NEGLIGIBLE_SHIFT
    ):
        return drawing
    full = matrix.copy()
    full[:, 2] *= np.array(drawing.size, dtype=np.float32)
    # findTransformECC maps template coordinates to the moving image, so it is the inverse map of the warp. The strip the
    # warp uncovers at an edge is filled by mirroring colours (replicating the last pixel would smear it into streaks).
    # Alpha is replicated instead: the strip must continue what the drawing does at that edge (opaque stays opaque, so
    # no hole opens in a texture that fills its canvas), and replicated transparency leaves no mirrored ghost either.
    flags = cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP
    pixels = np.asarray(drawing.convert("RGBA"))
    colour = cv2.warpAffine(pixels[..., :3], full, drawing.size, flags=flags, borderMode=cv2.BORDER_REFLECT_101)
    if "A" not in drawing.getbands():
        return Image.fromarray(colour)
    alpha = cv2.warpAffine(pixels[..., 3], full, drawing.size, flags=flags, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(np.dstack([colour, alpha]), mode="RGBA")
