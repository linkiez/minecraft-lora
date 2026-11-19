"""Render cutout textures (transparent background) so their outline comes from the drawing, not the source."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from block_refinement import is_grayscale_source, refine_block_definition, upscaled_source_alpha
from mosaic_detection import MOSAIC_LIMIT, mosaic_score
from purebdcraft_creative import texture_category
from qwen_cutout_keying import (
    MAX_ACCEPTABLE_TINT,
    MAX_KEY_ATTEMPTS,
    MAX_LAYOUT_ATTEMPTS,
    KeyColour,
    alternative_key_colour,
    choose_key_colour,
    cutout_prompt,
    extract_cutout,
    flatten_on_key,
    key_tint,
    MAX_SILHOUETTE_MISMATCH,
    leaves_source_layout,
    silhouette_mismatch,
    silhouette_masks,
    solidify,
    source_opacity,
    spills_beyond_source,
)
from resourcepack_layout import target_size
from texture_frames import rgb_with_transparency_bleed

RenderFrame = Callable[[Image.Image, str, str, str | None], Image.Image]
# Qwen-Image-2.1 leaves a faint alpha (1-15) over the background and 254 inside; below the floor is background,
# above the ceiling is solid, and the range between keeps the antialiased edge.
NATIVE_ALPHA_FLOOR = 32.0
NATIVE_ALPHA_CEIL = 224.0
# Width (output px) of the antialiased edge where a drawing is cut at the grown source silhouette.
NATIVE_CLIP_EDGE = 1.0
# A drawing missing at most this share of the source pixels (thin glow, sparse sparkles) is kept with its own shape
# when no attempt matched the layout; beyond it the drawing is forced into the source outline.
MAX_PARTIAL_MISMATCH = 0.4
# Free-shape icons stay this many source pixels away from the tile edges (Minecraft icons never touch them).
ICON_MARGIN_PER_SOURCE_PIXEL = 1.0
# Pixels this solid in the drawing lend their colour to the semi-transparent edge.
NATIVE_SOLID_ALPHA = 0.98


def render_keyed_cutout_frame(
    frame: Image.Image,
    relative_path: Path,
    resolution: int,
    render_frame: RenderFrame,
    base_key: str,
    seed_key: str | None,
) -> Image.Image | None:
    """Redraw a cutout on a flat key colour and take its contour from the drawing, not the source.

    Partial transparency (glass panes) is not drawn by the model: the content is flattened as solid and the
    source opacity is applied afterwards. A drawing tinted by the key is retried on the key furthest from what was
    drawn, and one that abandons the source layout is retried on another seed. Returns None when no attempt gave
    a usable silhouette, so the caller can use the source-alpha path.
    """
    size = target_size(frame.size, resolution)
    solid_frame = solidify(frame)
    for attempt in range(MAX_LAYOUT_ATTEMPTS):
        attempt_seed = seed_key if attempt == 0 else f"{seed_key or base_key}#layout{attempt}"
        key: KeyColour | None = choose_key_colour(solid_frame)
        tried: tuple[str, ...] = ()
        best: tuple[float, Image.Image, Image.Image] | None = None
        for _ in range(MAX_KEY_ATTEMPTS):
            if key is None:
                break
            tried += (key.name,)
            prompt = cutout_prompt(relative_path.stem.replace("_", " "), key, texture_category(relative_path))
            rendered = render_frame(flatten_on_key(solid_frame, key), prompt, base_key, attempt_seed)
            extracted = extract_cutout(rendered, solid_frame, key.rgb, size)
            if extracted is not None:
                tint = key_tint(*extracted, key.rgb)
                if best is None or tint < best[0]:
                    best = (tint, *extracted)
                if tint <= MAX_ACCEPTABLE_TINT:
                    break
            key = alternative_key_colour(solid_frame, rendered, tried)
        if best is None or leaves_source_layout(best[2], solid_frame):
            continue
        _, rgb, alpha = best
        # The block refinement mixes the blurred source into the drawing; on an icon that only adds blotches.
        is_item = texture_category(relative_path) == "item"
        refined = rgb.convert("RGBA") if is_item else refine_block_definition(rgb, frame, resolution, animated=False)
        opacity = np.asarray(alpha, dtype=np.float32) * source_opacity(frame, size)
        refined.putalpha(Image.fromarray(np.rint(opacity).astype(np.uint8), mode="L"))
        return refined
    return None


def _sharp_clip_mask(grown: np.ndarray) -> np.ndarray:
    """The smooth grown silhouette with a sharp, slightly antialiased edge instead of its soft ramp."""
    inside = (grown >= 0.5).astype(np.float32)
    return np.clip(cv2.GaussianBlur(inside, (0, 0), NATIVE_CLIP_EDGE), 0.0, 1.0)


def _clean_native_alpha(alpha: np.ndarray) -> np.ndarray:
    return np.clip((alpha - NATIVE_ALPHA_FLOOR) / (NATIVE_ALPHA_CEIL - NATIVE_ALPHA_FLOOR), 0.0, 1.0)


def _with_alpha(
    rendered: Image.Image, alpha: np.ndarray, frame: Image.Image, colour_alpha: np.ndarray | None = None
) -> Image.Image:
    """The drawing's colours bled out from its solid pixels, with ``alpha`` (0..1) as the transparency.

    ``colour_alpha`` says which pixels the model actually drew (default: ``alpha``); colours are taken only from those.
    """
    solid = np.where((alpha if colour_alpha is None else colour_alpha) >= NATIVE_SOLID_ALPHA, 255, 0).astype(np.uint8)
    rgba = np.dstack([np.asarray(rendered.convert("RGB")), solid])
    rgb = rgb_with_transparency_bleed(Image.fromarray(rgba, mode="RGBA")) if solid.any() else rendered.convert("RGB")
    if is_grayscale_source(frame):  # tinted by the game at runtime; any added hue would corrupt the tint
        rgb = rgb.convert("L").convert("RGB")
    output = rgb.convert("RGBA")
    output.putalpha(Image.fromarray(np.rint(alpha * 255.0).astype(np.uint8), mode="L"))
    return output


def fit_inside_margin(drawing: Image.Image, margin: int) -> Image.Image:
    """Shrink and centre the visible part of ``drawing`` when it comes closer than ``margin`` px to an edge.

    Parameters
    ----------
    drawing : PIL.Image.Image
        RGBA drawing.
    margin : int
        Empty border, in pixels, the visible part must keep on every side.

    Returns
    -------
    PIL.Image.Image
        The drawing unchanged when it already keeps the margin, otherwise its visible part scaled down (aspect kept)
        and centred inside the margin.
    """
    box = drawing.getchannel("A").getbbox()
    width, height = drawing.size
    if box is None or (box[0] >= margin and box[1] >= margin and box[2] <= width - margin and box[3] <= height - margin):
        return drawing
    content = drawing.crop(box)
    scale = min(1.0, (width - 2 * margin) / content.width, (height - 2 * margin) / content.height)
    size = (max(1, round(content.width * scale)), max(1, round(content.height * scale)))
    content = content.resize(size, Image.Resampling.LANCZOS)
    fitted = Image.new("RGBA", drawing.size, (0, 0, 0, 0))
    fitted.paste(content, ((width - size[0]) // 2, (height - size[1]) // 2))
    return fitted


def render_native_alpha_cutout_frame(
    frame: Image.Image,
    resolution: int,
    render_frame: RenderFrame,
    base_key: str,
    seed_key: str | None,
    clip_to_source: bool = True,
) -> Image.Image:
    """Render a cutout with a model that draws its own alpha (Qwen-Image-2.1) and keep the source's outer shape.

    With ``clip_to_source`` off (item icons) the drawing keeps the shape the model drew: no clip, no layout checks,
    no source-outline fallback; only the pixel-art redraw applies, and a drawing that reaches the tile edges is shrunk
    inside a one-source-pixel margin.

    The drawing's alpha is cleaned, limited to the grown source silhouette, and rejected when the drawing spills far
    beyond the source or leaves part of it empty; a rejected drawing is redrawn on another seed, and if every
    attempt fails, the last drawing takes the exact source outline. Partial source opacity (glass) is re-applied.
    A drawing with a patch of copied pixel art is redrawn on another seed too, and the least pixelated accepted drawing
    is kept. (A softened source input removed the grid but changed what the object was, so it is not used.)
    """
    size = target_size(frame.size, resolution)
    solid_frame = solidify(frame)
    grown, source_mask = silhouette_masks(solid_frame, size)
    clip_mask = _sharp_clip_mask(grown)
    pixel_scale = max(size[0] / max(1, frame.width), size[1] / max(1, frame.height))
    opacity = source_opacity(frame, size)
    rendered = frame
    drawn_alpha = np.zeros(size[::-1], dtype=np.float32)
    best: tuple[float, Image.Image] | None = None
    # Drawing that only missed part of the layout, with its share of missed source pixels.
    partial: tuple[float, Image.Image] | None = None

    def attempt(model_input: Image.Image, seed: str | None) -> Image.Image | None:
        nonlocal rendered, drawn_alpha, partial
        rendered = render_frame(model_input, "", base_key, seed).convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        drawn_alpha = _clean_native_alpha(np.asarray(rendered.getchannel("A"), dtype=np.float32))
        if not clip_to_source:
            margin = int(round(pixel_scale * ICON_MARGIN_PER_SOURCE_PIXEL))
            return fit_inside_margin(_with_alpha(rendered, drawn_alpha, frame), margin)
        if spills_beyond_source(drawn_alpha, source_mask, pixel_scale):
            return None
        alpha = np.minimum(drawn_alpha, clip_mask)
        drawing = _with_alpha(rendered, alpha * opacity, frame)
        missed = silhouette_mismatch(Image.fromarray(np.rint(alpha * 255.0).astype(np.uint8), mode="L"), solid_frame)
        if missed > MAX_SILHOUETTE_MISMATCH:
            if missed <= MAX_PARTIAL_MISMATCH and (partial is None or missed < partial[0]):
                partial = (missed, drawing)
            return None
        return drawing

    def keep(drawing: Image.Image | None) -> bool:
        """Remember the drawing; True when it is clean enough to stop."""
        nonlocal best
        if drawing is None:
            return False
        score = mosaic_score(drawing)
        if best is None or score < best[0]:
            best = (score, drawing)
        return score <= MOSAIC_LIMIT

    for index in range(MAX_LAYOUT_ATTEMPTS):
        seed = seed_key if index == 0 else f"{seed_key or base_key}#layout{index}"
        if keep(attempt(frame.convert("RGBA"), seed)):
            return best[1]
    if best is not None:
        return best[1]
    if partial is not None:  # it left out thin details (a glow outline); its own shape beats the source's pixels
        return partial[1]
    outline = upscaled_source_alpha(frame, size)
    fallback = np.asarray(outline, dtype=np.float32) / 255.0 if outline is not None else np.ones(size[::-1])
    # Colours come from what the model drew, never from whatever it left under its transparent pixels.
    return _with_alpha(rendered, fallback, frame, colour_alpha=drawn_alpha)
