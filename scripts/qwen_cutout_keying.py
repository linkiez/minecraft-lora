"""Chroma-key background handling for cutout block textures (a transparent background around the object).

The model ignores alpha, so a cutout is flattened on a single key colour, redrawn by the model on that flat
background, and the background is then removed by script. The drawn contour therefore follows the drawing
instead of the low-resolution source silhouette, which only limits where content may appear.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from texture_frames import rgb_with_transparency_bleed

KEY_COLOURS: dict[str, tuple[int, int, int]] = {
    "magenta": (255, 0, 255),
    "cyan": (0, 255, 255),
    "green": (0, 255, 0),
}
OPAQUE_ALPHA_THRESHOLD = 127
KEY_DISTANCE_PERCENTILE = 5
# Colour distance (0-441) below which a pixel is pure background and above which it is fully object.
KEY_DISTANCE_LOW = 70.0
KEY_DISTANCE_HIGH = 140.0
# How far, in source pixels, the drawing may extend beyond / must stay inside the source silhouette.
SILHOUETTE_GROW_PER_SOURCE_PIXEL = 0.25
# The hard source mask is a staircase at output size; blurring then re-steepening rounds it into a smooth contour.
SILHOUETTE_SMOOTHING_PER_SOURCE_PIXEL = 0.5
SILHOUETTE_SMOOTHING_STEEPNESS = 4.0
# An enclosed background-coloured region is a model blemish, not a window, when this much of it is source-opaque.
ENCLOSED_SPECK_SOURCE_FRACTION = 0.5
MIN_KEYED_COVERAGE = 0.35
# A drawing whose area further than OVERFLOW_MARGIN source pixels from the silhouette exceeds this share of the
# silhouette is another object than the source; clipping it would leave fragments, so it is rejected.
MAX_OVERFLOW = 0.25
OVERFLOW_MARGIN_PER_SOURCE_PIXEL = 1.0
# The model never reproduces the key exactly, so it is measured on the render where the silhouette is empty.
MEASURE_MIN_BACKGROUND_FRACTION = 0.02
MEASURE_MAX_DEVIATION = 90.0
MEASURE_MARGIN_PER_SOURCE_PIXEL = 2.0
# The model likes to paint a pale glow around the object: a lightened key colour touching the background.
# Only pixels up to this fraction of the way from the key to white count, so white objects survive.
GLOW_MAX_WHITENING = 0.7
GLOW_TOLERANCE = 40.0
GLOW_SOFTNESS_PER_SOURCE_PIXEL = 0.1
# A drawing tinted by the key (cyan leaves on a cyan background) loses those pixels to the keying. Pixels this
# close in hue (OpenCV hue is 0-179) and this saturated count as tinted; the render is retried on another key.
# The model copies the stair steps of the 16 px source into its contour; blurring the alpha and re-steepening it
# rounds steps and square notches smaller than this many source pixels without moving the overall shape.
CONTOUR_SMOOTHING_PER_SOURCE_PIXEL = 0.12
CONTOUR_SMOOTHING_STEEPNESS = 5.0
# Isolated key-hued specks (a leftover of the background inside a dark area) are removed below this area share.
TINT_SPECK_MAX_AREA_FRACTION = 0.004
TINT_SPECK_GROW_PER_SOURCE_PIXEL = 0.04
TINT_HUE_TOLERANCE = 12
# A source pixel counts as drawn when the keyed alpha covers this much of its cell; a cutout whose drawing leaves
# more than MAX_SILHOUETTE_MISMATCH of the source empty has changed the outer shape and is redone with the source outline.
MISMATCH_CELL_COVERAGE = 0.25
MAX_SILHOUETTE_MISMATCH = 0.2
# Sources made of rectangular islands are UV sheets of a block model. They are never keyed: a key background
# makes the model redraw the sheet as one object, and any shift breaks the mapping onto the model.
UV_SHEET_RECTANGULARITY = 0.8
# Sources this opaque are surfaces with small openings (leaves, grates). The model cannot place such openings where
# the source has them, so they are not keyed either.
DENSE_CUTOUT_COVERAGE = 0.6
# Antialiased edge pixels mix the drawing with the key; the solid area is shrunk by this many source pixels before
# edge colours are borrowed from it, so that mix never shows.
SOLID_EROSION_PER_SOURCE_PIXEL = 0.05
TINT_MIN_SATURATION = 90
TINT_MIN_VALUE = 80
MAX_ACCEPTABLE_TINT = 0.03
MAX_KEY_ATTEMPTS = 2
# A drawing that abandons the source layout is redrawn on another seed this many times before the source outline is used.
MAX_LAYOUT_ATTEMPTS = 2
# Only pixels this solid keep their own colour; edge pixels borrow it from the nearest solid neighbour.
SOLID_ALPHA_THRESHOLD = 0.98


@dataclass(frozen=True)
class KeyColour:
    """A fully saturated flat colour used as the temporary background of a cutout."""

    name: str
    rgb: tuple[int, int, int]

    @property
    def hex(self) -> str:
        return "#{:02X}{:02X}{:02X}".format(*self.rgb)


def is_cutout(frame: Image.Image) -> bool:
    """True for sources with a fully transparent background around visible content, whatever the content's alpha."""
    if "A" not in frame.getbands():
        return False
    lowest, highest = frame.convert("RGBA").getchannel("A").getextrema()
    return lowest == 0 and highest > 0


def solidify(frame: Image.Image) -> Image.Image:
    """Make every visible pixel fully opaque, so partial transparency is not mistaken for background."""
    rgba = frame.convert("RGBA")
    rgba.putalpha(rgba.getchannel("A").point(lambda value: 255 if value > 0 else 0))
    return rgba


def source_opacity(frame: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Opacity (0..1) of the source's visible pixels at output size, extended one pixel into transparent neighbours."""
    alpha = np.asarray(frame.convert("RGBA").getchannel("A"), dtype=np.float32) / 255.0
    visible = (alpha > 0).astype(np.float32)
    padded_alpha, padded_visible = np.pad(alpha, 1, mode="edge"), np.pad(visible, 1)
    height, width = alpha.shape
    window = [(dy, dx) for dy in range(3) for dx in range(3)]
    neighbour_sum = sum(padded_alpha[dy:dy + height, dx:dx + width] * padded_visible[dy:dy + height, dx:dx + width] for dy, dx in window)
    neighbour_count = sum(padded_visible[dy:dy + height, dx:dx + width] for dy, dx in window)
    extended = np.where(visible > 0, alpha, neighbour_sum / np.maximum(neighbour_count, 1.0))
    resized = Image.fromarray(extended, mode="F").resize(size, Image.Resampling.BILINEAR)
    return np.clip(np.asarray(resized, dtype=np.float32), 0.0, 1.0)


def _object_colours(frame: Image.Image) -> np.ndarray:
    pixels = np.asarray(frame.convert("RGBA"), dtype=np.float32)
    return pixels[pixels[..., 3] > OPAQUE_ALPHA_THRESHOLD][:, :3]


def rank_key_colours(object_colours: np.ndarray, excluded: tuple[str, ...] = ()) -> list[KeyColour]:
    """Key colours ordered from the one furthest from the given object colours to the closest."""
    names = [name for name in KEY_COLOURS if name not in excluded]
    if len(object_colours) == 0:
        return [KeyColour(name, KEY_COLOURS[name]) for name in names]

    def clearance(name: str) -> float:
        distances = np.linalg.norm(object_colours - np.array(KEY_COLOURS[name], dtype=np.float32), axis=1)
        return float(np.percentile(distances, KEY_DISTANCE_PERCENTILE))

    return [KeyColour(name, KEY_COLOURS[name]) for name in sorted(names, key=clearance, reverse=True)]


def choose_key_colour(frame: Image.Image) -> KeyColour:
    """Pick the key colour that sits furthest from the opaque colours of the object."""
    return rank_key_colours(_object_colours(frame))[0]


def alternative_key_colour(frame: Image.Image, rendered: Image.Image, tried: tuple[str, ...]) -> KeyColour | None:
    """Next key to try after a tinted render, judged against the source colours and what the model drew.

    The model invents colours the source never had (green leaves on a red vine), so the colours it actually
    drew decide which key stays clear of the drawing.
    """
    pixels = np.asarray(rendered.convert("RGB"), dtype=np.float32).reshape(-1, 3)[::16]
    previous = np.array(KEY_COLOURS[tried[-1]], dtype=np.float32)
    drawn = pixels[np.linalg.norm(pixels - previous, axis=1) > KEY_DISTANCE_LOW]
    ranked = rank_key_colours(np.concatenate([_object_colours(frame), drawn]), excluded=tried)
    return ranked[0] if ranked else None


def _tinted_mask(rgb: np.ndarray, key: tuple[int, int, int]) -> np.ndarray:
    """Pixels that are saturated and share the hue of the key."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    key_hue = int(cv2.cvtColor(np.array([[key]], dtype=np.uint8), cv2.COLOR_RGB2HSV)[0, 0, 0])
    hue_gap = np.abs(hsv[..., 0].astype(np.int16) - key_hue)
    hue_gap = np.minimum(hue_gap, 180 - hue_gap)
    return (hue_gap <= TINT_HUE_TOLERANCE) & (hsv[..., 1] >= TINT_MIN_SATURATION) & (hsv[..., 2] >= TINT_MIN_VALUE)


def key_tint(rgb: Image.Image, alpha: Image.Image, key: tuple[int, int, int]) -> float:
    """Fraction of visible pixels that are saturated and share the key's hue, i.e. drawing the key has tinted."""
    visible = np.asarray(alpha, dtype=np.uint8) > OPAQUE_ALPHA_THRESHOLD
    tinted = visible & _tinted_mask(np.asarray(rgb.convert("RGB"), dtype=np.uint8), key)
    return float(tinted.sum()) / max(1, int(visible.sum()))


def _remove_tint_specks(alpha: np.ndarray, rgb: np.ndarray, key: tuple[int, int, int], pixel_scale: float) -> np.ndarray:
    """Hide small key-hued blobs; large ones are a tinted drawing and are left to the retry on another key."""
    tinted = _tinted_mask(rgb, key) & (alpha > 0.5)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(tinted.astype(np.uint8), connectivity=8)
    limit = TINT_SPECK_MAX_AREA_FRACTION * alpha.size
    small = [i for i in range(1, labels_count) if stats[i, cv2.CC_STAT_AREA] <= limit]
    if not small:
        return alpha
    width = max(1, int(round(pixel_scale * TINT_SPECK_GROW_PER_SOURCE_PIXEL))) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    grown = cv2.dilate(np.isin(labels, small).astype(np.uint8), kernel)
    return np.where(grown > 0, 0.0, alpha)


def _smooth_contour(alpha: np.ndarray, pixel_scale: float) -> np.ndarray:
    """Round pixel stairs in the alpha contour."""
    blurred = cv2.GaussianBlur(alpha, (0, 0), pixel_scale * CONTOUR_SMOOTHING_PER_SOURCE_PIXEL)
    return np.clip((blurred - 0.5) * CONTOUR_SMOOTHING_STEEPNESS + 0.5, 0.0, 1.0)


def flatten_on_key(frame: Image.Image, key: KeyColour) -> Image.Image:
    """Composite a cutout on the key colour, which is what the model receives instead of transparency."""
    background = Image.new("RGBA", frame.size, (*key.rgb, 255))
    return Image.alpha_composite(background, frame.convert("RGBA")).convert("RGB")


# Opening sentence per category; it mirrors the caption the category LoRA was trained with.
CUTOUT_PROMPT_OPENINGS = {
    "block": "Creatively restyle this Minecraft block cutout named {name} as a polished cartoon game texture.",
    "item": (
        "Redesign this Minecraft item texture named {name} in the PureBDCraft visual standard as a polished "
        "hand-drawn inventory icon with a bold dark contour, clean antialiased curves and controlled cel shading. "
        "Keep its own colours and materials."
    ),
}


def cutout_prompt(name: str, key: KeyColour, category: str = "block") -> str:
    """Prompt for a cutout redrawn on a key colour.

    The block prompt asks for a surface that fills the frame, which makes the model enlarge a sparse cutout into
    one big object; a cutout must instead keep every shape where the source has it.
    """
    return (
        f"{CUTOUT_PROMPT_OPENINGS[category].format(name=name)} "
        "Keep every shape exactly where the source has it, at the same size and with the same outline: do not "
        "enlarge, move, merge, add or remove anything, and leave the empty areas empty. Do not add scenery, text, "
        "pixel grids, borders or shadows. "
        f"The background is one flat solid {key.name} colour {key.hex}, with no shading, no gradient, no texture "
        "and no shadow; the object itself never uses that colour."
    )


def key_alpha(rendered: Image.Image, key: tuple[float, ...]) -> np.ndarray:
    """Alpha in 0..1 from the colour distance to the key: 0 on the flat background, 1 on the drawn object."""
    pixels = np.asarray(rendered.convert("RGB"), dtype=np.float32)
    distance = np.linalg.norm(pixels - np.array(key, dtype=np.float32), axis=2)
    return np.clip((distance - KEY_DISTANCE_LOW) / (KEY_DISTANCE_HIGH - KEY_DISTANCE_LOW), 0.0, 1.0)


def silhouette_masks(frame: Image.Image, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return the smooth grown silhouette (float) and the plain source mask (bool) at the output size."""
    source_alpha = frame.convert("RGBA").getchannel("A")
    mask = (np.asarray(source_alpha.resize(size, Image.Resampling.NEAREST)) > OPAQUE_ALPHA_THRESHOLD).astype(np.uint8)
    pixel_scale = max(size[0] / max(1, frame.width), size[1] / max(1, frame.height))
    width = max(1, int(round(pixel_scale * SILHOUETTE_GROW_PER_SOURCE_PIXEL))) * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    grown = cv2.dilate(mask, kernel).astype(np.float32)
    blurred = cv2.GaussianBlur(grown, (0, 0), pixel_scale * SILHOUETTE_SMOOTHING_PER_SOURCE_PIXEL)
    smooth = np.clip((blurred - 0.5) * SILHOUETTE_SMOOTHING_STEEPNESS + 0.5, 0.0, 1.0)
    return smooth, mask.astype(bool)


def _fill_enclosed_specks(alpha: np.ndarray, source_mask: np.ndarray) -> np.ndarray:
    """Make enclosed transparent regions opaque when the source is solid there (model painted background inside)."""
    labels_count, labels = cv2.connectedComponents((alpha < 0.5).astype(np.uint8), connectivity=4)
    if labels_count <= 1:
        return alpha
    flat_labels = labels.ravel()
    totals = np.bincount(flat_labels, minlength=labels_count).astype(np.float64)
    inside = np.bincount(flat_labels, weights=source_mask.ravel().astype(np.float64), minlength=labels_count)
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    fill = inside / np.maximum(totals, 1.0) > ENCLOSED_SPECK_SOURCE_FRACTION
    fill[0] = False
    fill[border] = False
    return np.where(fill[labels], 1.0, alpha)


def measure_background(rendered: np.ndarray, empty: np.ndarray, nominal: tuple[int, int, int]) -> np.ndarray:
    """Median colour of the render where the source silhouette is empty, or the nominal key when unreliable."""
    nominal_colour = np.array(nominal, dtype=np.float32)
    if float(empty.mean()) < MEASURE_MIN_BACKGROUND_FRACTION:
        return nominal_colour
    measured = np.median(rendered[empty], axis=0)
    return measured if float(np.linalg.norm(measured - nominal_colour)) <= MEASURE_MAX_DEVIATION else nominal_colour


def _border_connected(candidate: np.ndarray) -> np.ndarray:
    """Pixels of the candidate mask that belong to a region touching the image border."""
    labels_count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
    border = np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    return np.isin(labels, border) if labels_count > 1 else np.zeros_like(candidate)


def glow_mask(rendered: np.ndarray, key: np.ndarray, pixel_scale: float) -> np.ndarray:
    """Soft 0..1 mask of the pale halo that connects to the background; 1 means glow to be removed."""
    towards_white = np.array([255.0, 255.0, 255.0], dtype=np.float32) - key
    offset = rendered - key
    whitening = np.clip(offset @ towards_white / max(float(towards_white @ towards_white), 1.0), 0.0, GLOW_MAX_WHITENING)
    distance_to_ray = np.linalg.norm(offset - whitening[..., None] * towards_white, axis=2)
    connected = _border_connected(distance_to_ray < GLOW_TOLERANCE)
    return cv2.GaussianBlur(connected.astype(np.float32), (0, 0), max(0.5, pixel_scale * GLOW_SOFTNESS_PER_SOURCE_PIXEL))


def extract_cutout(
    rendered: Image.Image,
    frame: Image.Image,
    key: tuple[int, int, int],
    size: tuple[int, int],
) -> tuple[Image.Image, Image.Image] | None:
    """Separate a key-coloured render into key-free RGB and an alpha mask limited to the source silhouette.

    The drawn contour decides the edges, the grown source silhouette discards anything invented outside it,
    and enclosed background-coloured specks inside the source silhouette are filled. Returns
    None when too little of the silhouette survived keying or the drawing spills far beyond it, so the caller can
    fall back to the source alpha.
    """
    resized = rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32)
    grown, source_mask = silhouette_masks(frame, size)
    pixel_scale = max(size[0] / max(1, frame.width), size[1] / max(1, frame.height))
    margin = max(1, int(round(pixel_scale * MEASURE_MARGIN_PER_SOURCE_PIXEL))) * 2 + 1
    far_from_object = cv2.dilate(source_mask.astype(np.uint8), np.ones((margin, margin), np.uint8)) == 0
    measured = measure_background(pixels, far_from_object, key)

    keyed_alpha = key_alpha(resized, tuple(measured))
    halo = glow_mask(pixels, measured, pixel_scale)
    alpha = np.minimum(_fill_enclosed_specks(keyed_alpha, source_mask), grown) * (1.0 - halo)
    alpha = _smooth_contour(_remove_tint_specks(alpha, np.asarray(resized, dtype=np.uint8), key, pixel_scale), pixel_scale)

    silhouette_area = float(grown.sum())
    if silhouette_area <= 0.0 or float(alpha.sum()) / silhouette_area < MIN_KEYED_COVERAGE:
        return None
    if spills_beyond_source(keyed_alpha * (1.0 - halo), source_mask, pixel_scale):
        return None

    # Edge colours come from solid drawn pixels, so no key or glow colour can reach a pixel that stays visible.
    solid = np.where((keyed_alpha >= SOLID_ALPHA_THRESHOLD) & (halo < 0.5), 255, 0).astype(np.uint8)
    erosion = max(1, int(round(pixel_scale * SOLID_EROSION_PER_SOURCE_PIXEL))) * 2 + 1
    eroded = cv2.erode(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erosion, erosion)))
    solid = eroded if eroded.any() else solid
    bleeding = np.dstack([np.asarray(resized, dtype=np.uint8), solid])
    rgb = rgb_with_transparency_bleed(Image.fromarray(bleeding, mode="RGBA"))
    return rgb, Image.fromarray(np.rint(alpha * 255.0).astype(np.uint8), mode="L")


def spills_beyond_source(alpha: np.ndarray, source_mask: np.ndarray, pixel_scale: float) -> bool:
    """True when the drawing covers much more than the source: another object, which clipping would fragment."""
    reach = max(1, int(round(pixel_scale * OVERFLOW_MARGIN_PER_SOURCE_PIXEL))) * 2 + 1
    near_source = cv2.dilate(source_mask.astype(np.uint8), np.ones((reach, reach), np.uint8)) > 0
    spilled = (alpha > 0.5) & ~near_source
    return float(spilled.sum()) / max(1.0, float(source_mask.sum())) > MAX_OVERFLOW


def silhouette_mismatch(alpha: Image.Image, frame: Image.Image) -> float:
    """Share of the source's visible pixels that the keyed drawing left empty, judged on the source grid.

    A high value means the model drew something else than the source layout (a UV sheet redrawn as one object).
    """
    covered = np.asarray(alpha.resize(frame.size, Image.Resampling.BOX), dtype=np.float32) / 255.0 >= MISMATCH_CELL_COVERAGE
    visible = np.asarray(frame.convert("RGBA").getchannel("A")) > 0
    return float((visible & ~covered).sum()) / max(1, int(visible.sum()))


def is_uv_sheet(frame: Image.Image) -> bool:
    """True when the visible pixels form rectangular islands, as the unwrapped faces of a block model do."""
    visible = (np.asarray(frame.convert("RGBA").getchannel("A")) > 0).astype(np.uint8)
    labels_count, _, stats, _ = cv2.connectedComponentsWithStats(visible, connectivity=4)
    if labels_count <= 1:
        return False
    boxes = stats[1:, cv2.CC_STAT_WIDTH].astype(np.int64) * stats[1:, cv2.CC_STAT_HEIGHT]
    return float(visible.sum()) / float(boxes.sum()) >= UV_SHEET_RECTANGULARITY


def keeps_source_outline(frame: Image.Image) -> bool:
    """True for cutouts that are never keyed and take the exact source outline: UV sheets and dense surfaces."""
    visible = np.asarray(frame.convert("RGBA").getchannel("A")) > 0
    return is_uv_sheet(frame) or float(visible.mean()) >= DENSE_CUTOUT_COVERAGE


def leaves_source_layout(alpha: Image.Image | None, frame: Image.Image) -> bool:
    """True when the keyed drawing occupies a clearly different area than the source (None: keying gave nothing)."""
    return alpha is None or silhouette_mismatch(alpha, frame) > MAX_SILHOUETTE_MISMATCH
