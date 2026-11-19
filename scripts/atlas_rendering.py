"""Render UV atlases (entities, armour and model textures) with a model that keeps the layout (Qwen-Image-2.1).

An atlas is a set of pixel-aligned islands on transparency. Sent as it is, the model treats every island as an
object: it outlines it and gives it a bevel and a drop shadow, which become dark seams on the 3D model. So the islands
are first extended into the gaps (an opaque atlas with no edges to outline), the drawing is cut back with the source
alpha enlarged without interpolation (the islands stay pixel-exact), and its colours are anchored to the source like a
block's, because the model drifts in hue and material (an orange cat came back red, an iron minecart wooden).
The pixel-art redraw used for icons is not applied: island boundaries are short straight edges and score as a mosaic.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from block_refinement import refine_block_definition
from purebdcraft_creative import texture_category
from qwen_cutout_keying import is_uv_sheet
from qwen_structural_processing import is_entity_texture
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
    """True for entity textures and for generic textures that are model skins (by folder or rectangular islands)."""
    if is_entity_texture(relative_path):
        return True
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
    animated: bool = False,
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
    animated : bool
        Whether the frame belongs to an animation (gentler source guidance).

    Returns
    -------
    PIL.Image.Image
        RGBA drawing; its alpha is the source alpha enlarged with nearest-neighbour sampling.
    """
    size = target_size(frame.size, resolution)
    rendered = render_frame(opaque_atlas(frame), "", base_key, seed_key, body=ATLAS_BODY)
    drawing = rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    # Refined while opaque: the block clean-up would treat the translucent islands' colours as premultiplied.
    refined = refine_block_definition(drawing, frame, resolution, animated=animated)
    refined.putalpha(frame.convert("RGBA").getchannel("A").resize(size, Image.Resampling.NEAREST))
    return refined
