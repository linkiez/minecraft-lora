"""Render UV atlases (entities, armour and model textures) with a model that keeps the layout (Qwen-Image-2.1).

An atlas is a set of pixel-aligned islands on transparency. Sent as it is, the model treats every island as an
object: it outlines it and gives it a bevel and a drop shadow, which become dark seams on the 3D model. So the islands
are first extended into the gaps (an opaque atlas with no edges to outline), the drawing is cut back with the source
alpha enlarged without interpolation (the islands stay pixel-exact), and its colours are matched to the source's
globally (``colour_matching``), because the model drifts in hue and material (an orange cat came back red, an iron
minecart wooden). The block refinement's per-pixel anchor was used first: it smeared small bright details (a badge on
a citizen's shirt) and dark hair across region boundaries.
The drawing also comes back a few percent narrower than the canvas and moved sideways, which leaves the artwork left
of its islands, so it is registered to the source layout first (``layout_registration``).
The pixel-art redraw used for icons is not applied: island boundaries are short straight edges and score as a mosaic.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from layout_registration import register_to_reference
from block_refinement import is_grayscale_source
from colour_matching import match_colour_statistics
from purebdcraft_creative import texture_category
from qwen_cutout_keying import is_uv_sheet
from qwen_structural_processing import is_entity_texture
from uv_model_textures import is_uv_model_texture
from resourcepack_layout import target_size
from texture_frames import rgb_with_transparency_bleed

RenderFrame = Callable[..., Image.Image]
# Prompt body the renderer uses for an atlas (see ``qwen21_renderer.CATEGORY_BODIES``).
ATLAS_BODY = "atlas"
# A generic texture is an atlas when it has at least this many rectangular islands. One rectangle is an icon, and
# items or particles made of rectangles (doors, sparkles) are not atlases, so only the generic category is checked.
MIN_ATLAS_ISLANDS = 2
# Generic folders that hold model skins; their islands often touch and form one irregular shape.
ATLAS_FOLDERS = frozenset({"models", "armor", "entities", "mob", "cape", "quark_variant_chests"})


def is_atlas_texture(relative_path: Path, frame: Image.Image) -> bool:
    """True for entity textures, the skin of a 3D item model, and generic textures that are model skins."""
    if is_entity_texture(relative_path) or is_uv_model_texture(relative_path):
        return True  # an item model's skin is scattered islands, not an icon, whatever the shape of its islands
    if texture_category(relative_path) != "texture":
        return False
    if ATLAS_FOLDERS & set(relative_path.parts):
        return True
    visible = (np.asarray(frame.convert("RGBA").getchannel("A")) > 0).astype(np.uint8)
    islands = cv2.connectedComponents(visible, connectivity=4)[0] - 1
    return islands >= MIN_ATLAS_ISLANDS and is_uv_sheet(frame)


def opaque_atlas(frame: Image.Image) -> Image.Image:
    """The atlas with every transparent pixel taking the colour of the nearest island, fully opaque."""
    return rgb_with_transparency_bleed(frame.convert("RGBA")).convert("RGBA")


def render_atlas_frame(
    frame: Image.Image,
    resolution: int,
    render_frame: RenderFrame,
    base_key: str,
    seed_key: str | None,
) -> Image.Image:
    """Redraw one atlas frame and return it at the target size with the source's exact alpha.

    Parameters
    ----------
    frame : PIL.Image.Image
        One frame of the source atlas.
    resolution : int
        Output pixels per 16 source pixels.
    render_frame : RenderFrame
        The model renderer; it builds its prompt from ``base_key`` and the ``body="atlas"`` override.
    base_key, seed_key : str
        Texture key and seed key, as for the other texture paths.

    Returns
    -------
    PIL.Image.Image
        RGBA drawing, aligned to the source layout; its alpha is the source alpha enlarged with nearest-neighbour
        sampling.
    """
    size = target_size(frame.size, resolution)
    opaque = opaque_atlas(frame)
    rendered = render_frame(opaque, "", base_key, seed_key, body=ATLAS_BODY)
    drawing = register_to_reference(rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS), opaque)
    corrected = match_colour_statistics(drawing, frame)
    if is_grayscale_source(frame):  # a mask tinted by the game: any hue would corrupt the tint
        corrected = corrected.convert("L").convert("RGB")
    output = corrected.convert("RGBA")
    output.putalpha(frame.convert("RGBA").getchannel("A").resize(size, Image.Resampling.NEAREST))
    return output
