"""Creative and structural frame assembly for Qwen-generated Minecraft textures."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops

from resourcepack_layout import copy_texture_metadata, target_size
from colour_matching import match_colour_statistics
from texture_groups import armor_set, is_face_icon, texture_group
from texture_frames import (
    flatten_on_colour,
    material_colour,
    animation_grid,
    assemble_animation_frames,
    load_texture_metadata,
    split_animation_frames,
)
from generate_pbr_maps import generate_for_texture, save_image_atomic
from purebdcraft_creative import prompt_for, texture_category
from qwen_cutout_keying import (
    is_cutout,
    keeps_source_outline,
)
from layout_registration import register_to_reference
from atlas_rendering import is_atlas_texture, render_atlas_frame
from native_resolution import native_resolution_frames
from pixel_art_upscale import pixel_art_upscale
from qwen_structural_processing import (
    is_entity_texture,
    is_valid_image,
    load_source_image,
    upscale_structural_texture_if_needed,
)
from remove_connected_background import connected_background_mask
from block_refinement import (
    cleanup_transparent_rgb,
    refine_block_definition,
    source_block_reference_frame,
    upscaled_source_alpha,
)
from cutout_rendering import render_keyed_cutout_frame, render_native_alpha_cutout_frame

RenderFrame = Callable[[Image.Image, str, str, str | None], Image.Image]
# A source this small (a 3 x 3 leaf particle) has nothing for the model to redraw: given only the name it invents a
# scene (a whole tree on a 3 x 3 jacaranda leaf, a flower on a cloud for a snowblossom). It is only enlarged. (Blocks
# are tiles and are always redrawn.)
TINY_SOURCE_SIDE = 8

ANIMATION_MOTION_STRENGTH = 1.0
MAX_SCROLL_DETECTION_SIZE = 64
SCROLL_MATCH_TOLERANCE = 1.0
TEXTURE_VARIANT_SUFFIXES = {
    "top", "bottom", "side", "side0", "side1", "side2", "side3", "front", "back", "left", "right",
    "north", "south", "east", "west", "up", "down", "inner", "outer", "end", "middle", "corner", "cap",
    "open", "closed", "on", "off", "lit", "unlit", "powered", "unpowered", "flow", "still", "upper",
    "lower", "triggered", "crafting", "glow", "overlay", "cracked",
}
TEXTURE_VARIANT_PATTERNS = (
    re.compile(r"^(?:stage|age|heat|growth|layer|level|side|step|phase)\d*$"),
    re.compile(r"^\d+$"),
)


def texture_family_name(relative_path: Path) -> str:
    stem = relative_path.stem
    parts = stem.split("_")
    if len(parts) < 2:
        # A bare "stage5" names a variant of its directory; all of them share the name without the number.
        return stem.rstrip("0123456789") or stem
    while len(parts) > 1 and (
        parts[-1] in TEXTURE_VARIANT_SUFFIXES
        or any(pattern.match(parts[-1]) for pattern in TEXTURE_VARIANT_PATTERNS)
    ):
        parts.pop()
    return "_".join(parts) if parts else stem


def sibling_stems(source_path: Path) -> list[str]:
    """Stems of the textures next to ``source_path``: the candidates for its group (``texture_groups``)."""
    return sorted(path.stem for path in source_path.parent.glob("*.png"))


def has_internal_alpha_holes(frame: Image.Image) -> bool:
    if "A" not in frame.getbands():
        return False
    alpha = np.array(frame.convert("RGBA").getchannel("A"))
    transparent = alpha == 0
    if not transparent.any():
        return False
    labels_count, labels = cv2.connectedComponents(transparent.astype(np.uint8), connectivity=4)
    if labels_count <= 1:
        return False
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    return any(label not in border_labels for label in range(1, labels_count))


def internal_alpha_hole_mask(frame: Image.Image) -> Image.Image:
    alpha = np.array(frame.convert("RGBA").getchannel("A"))
    transparent = (alpha == 0).astype(np.uint8)
    labels_count, labels = cv2.connectedComponents(transparent, connectivity=4)
    if labels_count <= 1:
        return Image.new("L", frame.size, 0)
    border_labels = set(labels[0, :]) | set(labels[-1, :]) | set(labels[:, 0]) | set(labels[:, -1])
    hole_mask = np.zeros_like(alpha, dtype=np.uint8)
    for label in range(1, labels_count):
        if label not in border_labels:
            hole_mask[labels == label] = 255
    return Image.fromarray(hole_mask, mode="L")


def finalize_frame(
    rendered: Image.Image,
    source: Image.Image,
    resolution: int,
    preserve_alpha_mask: bool = False,
) -> Image.Image:
    size = target_size(source.size, resolution)
    rendered_rgba = rendered.convert("RGBA")
    resized = rendered_rgba.resize(size, Image.Resampling.LANCZOS)
    source_alpha = source.convert("RGBA").getchannel("A") if "A" in source.getbands() else None
    if source_alpha is None:
        return resized.convert("RGB")
    hole_alpha_resized = None
    if preserve_alpha_mask:
        hole_alpha_resized = internal_alpha_hole_mask(source).resize(size, Image.Resampling.LANCZOS)
    if source_alpha.getextrema() == (255, 255):
        resized.putalpha(Image.new("L", size, 255))
        return resized
    rendered_array = np.asarray(rendered_rgba)
    background = connected_background_mask(rendered_array, minimum_lightness=145, maximum_chroma=60)
    generated_alpha = Image.fromarray(np.where(background, 0, 255).astype(np.uint8), mode="L")
    if generated_alpha.getextrema() == (255, 255):
        generated_alpha = source_alpha.resize(rendered_rgba.size, Image.Resampling.LANCZOS)
    alpha = generated_alpha.resize(size, Image.Resampling.LANCZOS)
    if preserve_alpha_mask and hole_alpha_resized is not None:
        alpha = ImageChops.subtract(alpha, hole_alpha_resized)
    resized.putalpha(alpha)
    return cleanup_transparent_rgb(resized)


def animate_block_frame_from_anchor(
    anchor_frame: Image.Image,
    base_source: Image.Image,
    current_source: Image.Image,
) -> Image.Image:
    """Carry the source animation onto the anchor as a smooth colour delta, keeping the anchor's drawn detail."""
    anchor_array = np.asarray(anchor_frame.convert("RGB"), dtype=np.float32)
    base_array = np.asarray(base_source.convert("RGB"), dtype=np.float32)
    current_array = np.asarray(current_source.convert("RGB"), dtype=np.float32)
    animated = np.clip(anchor_array + (current_array - base_array) * ANIMATION_MOTION_STRENGTH, 0.0, 255.0)
    return Image.fromarray(animated.astype(np.uint8), mode="RGB")


def detect_cyclic_scroll(base_frame: Image.Image, current_frame: Image.Image) -> tuple[int, int] | None:
    """Return the (dx, dy) wrap-around shift that turns ``base_frame`` into ``current_frame``, if there is one."""
    if base_frame.size != current_frame.size or max(base_frame.size) > MAX_SCROLL_DETECTION_SIZE:
        return None
    base = np.asarray(base_frame.convert("RGBA"), dtype=np.int16)
    current = np.asarray(current_frame.convert("RGBA"), dtype=np.int16)
    if np.abs(current - base).mean() <= SCROLL_MATCH_TOLERANCE:
        return None
    height, width = base.shape[:2]
    for dy in range(height):
        for dx in range(width):
            if (dx or dy) and np.abs(np.roll(base, (dy, dx), axis=(0, 1)) - current).mean() <= SCROLL_MATCH_TOLERANCE:
                return dx, dy
    return None


def block_conditioning_frame(frame: Image.Image) -> Image.Image:
    """Flatten a block frame onto its mean material colour for the model.

    The model ignores alpha, so transparent pixels would otherwise reach it as arbitrary (usually black)
    colours and come back as dark fringes wherever its drawing and the source silhouette disagree.
    """
    lowest, highest = frame.convert("RGBA").getchannel("A").getextrema()
    if lowest >= 255 or highest == 0:
        return frame
    return flatten_on_colour(frame, material_colour(frame))


def align_to_conditioning(rendered: Image.Image, conditioning: Image.Image, frame: Image.Image) -> Image.Image:
    """The model's drawing registered to what it was shown, for sources with transparency.

    The model returns a layout a few percent narrower and shifted (``layout_registration``), which puts the artwork off
    the source islands once the source alpha is applied (the amendments signs). Opaque tiles are left alone: a warp
    would replicate their edges and break the seamless tiling.
    """
    if frame.convert("RGBA").getchannel("A").getextrema()[0] >= 255:
        return rendered
    return register_to_reference(rendered, conditioning)


def compose_block_frame(rgb: Image.Image, frame: Image.Image, resolution: int, animated: bool) -> Image.Image:
    """Refine a block frame and give it the transparency of its own source frame."""
    refined = refine_block_definition(rgb, frame, resolution, animated)
    alpha = upscaled_source_alpha(frame, refined.size)
    if alpha is not None:
        refined.putalpha(alpha)
    return refined


def render_consistent_animated_block_frames(
    frames: list[Image.Image],
    relative_path: Path,
    resolution: int,
    render_frame: RenderFrame,
    seed_key: str,
) -> list[Image.Image]:
    anchor_source = frames[0]
    anchor_rendered = render_frame(
        block_conditioning_frame(anchor_source),
        prompt_for(relative_path),
        f"{relative_path.as_posix()}__frame_0000",
        seed_key,
    )
    # One render defines the drawn detail; every frame reuses it, is refined exactly once and takes its
    # motion and transparency from its own source frame, so the animation cannot drift between frames.
    size = target_size(anchor_source.size, resolution)
    anchor_rendered = align_to_conditioning(anchor_rendered, block_conditioning_frame(anchor_source), anchor_source)
    anchor_base = anchor_rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    base_source = source_block_reference_frame(anchor_source, size)
    generated_frames: list[Image.Image] = []
    for frame in frames:
        scroll = detect_cyclic_scroll(anchor_source, frame)
        if scroll is not None:
            # A scrolling source (flowing liquids) moves the drawing itself, wrapped like the source.
            shift_x = round(scroll[0] * size[0] / anchor_source.width)
            shift_y = round(scroll[1] * size[1] / anchor_source.height)
            animated = ImageChops.offset(anchor_base, shift_x, shift_y)
        else:
            animated = animate_block_frame_from_anchor(
                anchor_base, base_source, source_block_reference_frame(frame, size)
            )
        generated_frames.append(compose_block_frame(animated, frame, resolution, animated=True))
    return generated_frames


def render_standard_texture_frames(
    frames: list[Image.Image],
    relative_path: Path,
    resolution: int,
    render_frame: RenderFrame,
    frame_count: int,
    is_block_texture: bool,
    seed_key: str,
    native_alpha: bool = False,
) -> list[Image.Image]:
    generated_frames: list[Image.Image] = []
    for frame_index, frame in enumerate(frames):
        base_key = f"{relative_path.as_posix()}__frame_{frame_index:04d}"
        is_item = texture_category(relative_path) == "item"
        # UV sheets and dense surfaces keep the exact source outline whatever the model.
        own_outline = is_cutout(frame) and not (is_block_texture and keeps_source_outline(frame))
        if native_alpha and own_outline:
            # Cutouts keep the outline the model drew; only UV sheets and dense surfaces (above) keep the source's.
            generated_frames.append(render_native_alpha_cutout_frame(frame, resolution, render_frame, base_key, seed_key))
            continue
        # Without native alpha, items are always keyed icons and blocks are keyed unless they keep the outline.
        if not native_alpha and own_outline and (is_item or is_block_texture):
            keyed = render_keyed_cutout_frame(
                frame, relative_path, resolution, render_frame, base_key, seed_key
            )
            if keyed is not None:
                generated_frames.append(keyed)
                continue
        conditioning = block_conditioning_frame(frame) if is_block_texture else frame
        rendered = align_to_conditioning(
            render_frame(conditioning, prompt_for(relative_path), base_key, seed_key), conditioning, frame
        )
        size = target_size(frame.size, resolution)
        rendered_rgb = rendered.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        if is_block_texture:
            # Blocks keep the full rendered surface and take their silhouette from the source alpha.
            generated_frames.append(compose_block_frame(rendered_rgb, frame, resolution, animated=frame_count > 1))
            continue
        if is_item and is_cutout(frame):
            # The model paints its own backdrop (often a fake checkerboard); the source alpha decides the outline.
            icon = rendered_rgb.convert("RGBA")
            icon.putalpha(upscaled_source_alpha(frame, size))
            generated_frames.append(cleanup_transparent_rgb(icon))
            continue
        has_alpha = "A" in frame.getbands() and frame.convert("RGBA").getchannel("A").getextrema() != (255, 255)
        if is_face_icon(relative_path):
            # The model normalises skin to one light tan; the source's skin tone (dark, pale, undead) is restored.
            rendered = match_colour_statistics(rendered, frame)
        generated_frames.append(
            finalize_frame(
                rendered,
                frame,
                resolution,
                preserve_alpha_mask=has_alpha and has_internal_alpha_holes(frame),
            )
        )
    return generated_frames


def is_consistency_anchored_animated_block_texture(relative_path: Path, frames: list[Image.Image]) -> bool:
    return texture_category(relative_path) == "block" and len(frames) > 1


def selection_category(relative_path: Path) -> str | None:
    """Category used by ``--only-category``: the creative category, or ``entity`` for entity atlases."""
    return "entity" if is_entity_texture(relative_path) else texture_category(relative_path)


def is_never_generated(relative_path: Path) -> bool:
    """True for armour trim palettes and masks (``trims/...``, ``armor/trim/...``).

    The game recolours them by swapping exact key colours, which any redraw or resampling would break, so the
    original (or the reference pack's) is kept. A block in a ``trim`` folder (pillar trims) is an ordinary texture.
    """
    parts = relative_path.parts
    return "trims" in parts or any(first == "armor" and second == "trim" for first, second in zip(parts, parts[1:]))


def resolve_items(
    discovered: dict[Path, Path],
    requested_paths: list[str],
    only_qwen: bool,
    only_categories: list[str] | None,
    reference_root: Path | None,
) -> list[tuple[Path, Path]]:
    if requested_paths:
        requested = [Path(relative_path) for relative_path in requested_paths]
        missing = [relative_path for relative_path in requested if relative_path not in discovered]
        if missing:
            raise FileNotFoundError(f"Textures not found: {', '.join(map(str, missing))}")
        items = [(relative_path, discovered[relative_path]) for relative_path in requested]
    else:
        items = sorted((path, source) for path, source in discovered.items() if not is_never_generated(path))
    if only_qwen:
        items = [(path, source) for path, source in items if texture_category(path) is not None]
    if only_categories:
        items = [(path, source) for path, source in items if selection_category(path) in only_categories]
    if reference_root is None:  # regenerate everything, including what the reference pack already has
        return items
    return [(path, source) for path, source in items if not (reference_root / path).is_file()]


def process_texture(
    source_path: Path,
    output_path: Path,
    output_root: Path,
    reference_root: Path | None,
    resolution: int,
    normal_strength: float,
    render_frame: RenderFrame,
    overwrite: bool,
    native_alpha: bool = False,
    seed_salt: str = "",
) -> bool:
    """Generate one texture (and its PBR maps) into ``output_path``; False when it already existed.

    ``seed_salt`` is appended to the texture's group seed to draw it again with a different seed (the review UI).
    """
    relative_path = output_path.relative_to(output_root)
    # With a model that keeps the atlas layout, entities are redrawn; otherwise they are only vectorised.
    entity = native_alpha and is_entity_texture(relative_path)
    structural_result = None if entity else upscale_structural_texture_if_needed(
        relative_path,
        source_path,
        output_path,
        output_root,
        reference_root,
        resolution,
        normal_strength,
        overwrite,
    )
    if structural_result is not None:
        return structural_result
    if is_valid_image(output_path) and not overwrite:
        # Resume path: keep the albedo, but complete PBR maps lost to an interrupted run.
        generate_for_texture(output_path, output_root, reference_root, normal_strength, overwrite=False)
        return False
    source = load_source_image(source_path)
    metadata = load_texture_metadata(source_path)
    _, _, columns, rows = animation_grid(source, metadata)
    # A texture that is only an enlargement of smaller art is drawn from the art itself (see native_resolution).
    frames = native_resolution_frames(split_animation_frames(source, metadata))
    frame_count = len(frames)
    # Textures of one group (same mod, folders and name prefix) and every frame of an animation share one seed.
    # An armour set's icons and its worn-model UV maps are one object, so they share a seed across folders too.
    armour = armor_set(relative_path)
    seed_key = f"armor/{armour}" if armour else texture_group(relative_path, sibling_stems(source_path))
    if seed_salt:
        seed_key = f"{seed_key}#seed{seed_salt}"
    if max(frames[0].size) <= TINY_SOURCE_SIDE and texture_category(relative_path) != "block":
        generated_frames = [pixel_art_upscale(frame, target_size(frame.size, resolution)) for frame in frames]
    elif native_alpha and is_atlas_texture(relative_path, frames[0]):
        generated_frames = [
            render_atlas_frame(
                frame,
                resolution,
                render_frame,
                f"{relative_path.as_posix()}__frame_{index:04d}",
                seed_key,
            )
            for index, frame in enumerate(frames)
        ]
    elif is_consistency_anchored_animated_block_texture(relative_path, frames):
        generated_frames = render_consistent_animated_block_frames(
            frames, relative_path, resolution, render_frame, seed_key
        )
    else:
        generated_frames = render_standard_texture_frames(
            frames,
            relative_path,
            resolution,
            render_frame,
            frame_count,
            texture_category(relative_path) == "block",
            seed_key,
            native_alpha,
        )
    output = assemble_animation_frames(generated_frames, columns, rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image_atomic(output, output_path, optimize=True)
    copy_texture_metadata(source_path, output_path)
    generate_for_texture(output_path, output_root, reference_root, normal_strength, overwrite=True)
    return True
