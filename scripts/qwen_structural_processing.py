"""Structural processing for Minecraft GUI and entity textures."""

from __future__ import annotations

import shutil
from pathlib import Path

from PIL import Image

from pixel_art_upscale import pixel_art_upscale
from resourcepack_layout import copy_texture_metadata, target_size
from texture_frames import (
    animation_grid,
    assemble_animation_frames,
    load_texture_metadata,
    split_animation_frames,
)
from generate_pbr_maps import generate_for_texture, save_image_atomic


def load_source_image(path: Path) -> Image.Image:
    """Load a texture, expanding palette/colour-key transparency into a real alpha channel."""
    with Image.open(path) as opened:
        image = opened.copy()
    if "transparency" in image.info:
        image = image.convert("RGBA")
    return image


def is_valid_image(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


# Folders holding interface graphics: vanilla ``gui`` and the ``screens`` some mods use for their own GUI.
GUI_FOLDERS = frozenset({"gui", "screens"})


def is_gui_texture(relative_path: Path) -> bool:
    parts = relative_path.parts
    return "textures" in parts and bool(GUI_FOLDERS & set(parts[parts.index("textures") + 1 :]))


def is_entity_texture(relative_path: Path) -> bool:
    parts = relative_path.parts
    return "textures" in parts and "entity" in parts[parts.index("textures") + 1 :]


def remove_gui_pbr(output_path: Path) -> None:
    for suffix in ("_n", "_s"):
        pbr_path = output_path.with_name(f"{output_path.stem}{suffix}{output_path.suffix}")
        pbr_path.unlink(missing_ok=True)
        Path(f"{pbr_path}.mcmeta").unlink(missing_ok=True)


def upscale_structural_texture(
    source_path: Path,
    output_path: Path,
    output_root: Path,
    reference_root: Path | None,
    resolution: int,
    normal_strength: float,
    overwrite: bool,
    generate_pbr: bool,
) -> bool:
    if is_valid_image(output_path) and not overwrite:
        if generate_pbr:
            generate_for_texture(output_path, output_root, reference_root, normal_strength, overwrite=False)
        else:
            remove_gui_pbr(output_path)
        return False
    source = load_source_image(source_path)
    metadata = load_texture_metadata(source_path)
    _, _, columns, rows = animation_grid(source, metadata)
    frames = split_animation_frames(source, metadata)
    output_frames = [pixel_art_upscale(frame, target_size(frame.size, resolution)) for frame in frames]
    styled = assemble_animation_frames(output_frames, columns, rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image_atomic(styled, output_path, optimize=True)
    copy_texture_metadata(source_path, output_path)
    if generate_pbr:
        generate_for_texture(output_path, output_root, reference_root, normal_strength, overwrite=True)
    else:
        remove_gui_pbr(output_path)
    return True


def upscale_entity_texture(
    source_path: Path,
    output_path: Path,
    output_root: Path,
    reference_root: Path | None,
    resolution: int,
    normal_strength: float,
    overwrite: bool,
) -> bool:
    return upscale_structural_texture(
        source_path,
        output_path,
        output_root,
        reference_root,
        resolution,
        normal_strength,
        overwrite,
        generate_pbr=True,
    )


def upscale_structural_texture_if_needed(
    relative_path: Path,
    source_path: Path,
    output_path: Path,
    output_root: Path,
    reference_root: Path | None,
    resolution: int,
    normal_strength: float,
    overwrite: bool,
) -> bool | None:
    if is_gui_texture(relative_path):
        if not is_valid_image(source_path):
            unchanged = output_path.is_file() and output_path.read_bytes() == source_path.read_bytes()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            if not unchanged:
                shutil.copy2(source_path, output_path)
            copy_texture_metadata(source_path, output_path)
            remove_gui_pbr(output_path)
            return not unchanged
        return upscale_structural_texture(
            source_path,
            output_path,
            output_root,
            reference_root,
            resolution,
            normal_strength,
            overwrite,
            generate_pbr=False,
        )
    if is_entity_texture(relative_path):
        return upscale_entity_texture(
            source_path,
            output_path,
            output_root,
            reference_root,
            resolution,
            normal_strength,
            overwrite,
        )
    return None
