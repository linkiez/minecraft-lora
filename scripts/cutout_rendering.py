"""Render cutout textures (transparent background) so their outline comes from the drawing, not the source."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from block_refinement import refine_block_definition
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
    leaves_source_layout,
    solidify,
    source_opacity,
)
from resourcepack_layout import target_size

RenderFrame = Callable[[Image.Image, str, str, str | None], Image.Image]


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
