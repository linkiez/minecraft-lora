#!/usr/bin/env python3
"""Make near-identical texture variants (respawn_anchor_side0..4, lit/unlit, levels) share one drawing.

Each variant is rendered on its own, so the model redraws the parts that should not change. This pass groups the
variants of a family whose sources differ only in a small region, keeps the first one as the anchor, and rebuilds
every other member as the anchor's output plus the member's own output where its source differs from the anchor.
The pass is idempotent and works on an existing pack without rendering anything.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from generate_pbr_maps import generate_for_texture, save_image_atomic
from qwen_texture_processing import texture_family_name
from resourcepack_layout import discover_textures

# Two source pixels differ when any RGBA channel differs by more than this.
PIXEL_DIFFERENCE_TOLERANCE = 8
# A member is a variant of the anchor when at most this share of their visible pixels differ.
MAX_VARIANT_DIFFERENCE = 0.12
# The differing region is grown and feathered, in source pixels, so the member's detail blends into the anchor.
DIFFERENCE_GROW_PER_SOURCE_PIXEL = 1.5
DIFFERENCE_FEATHER_PER_SOURCE_PIXEL = 0.4
# PNG text chunk written on harmonised members, so a second pass leaves them alone; a re-rendered file lacks it.
ANCHOR_MARKER = "variant-anchor"


def variant_group_key(relative_path: Path) -> str:
    """Textures of one directory that share a family name are candidates for the same variant group."""
    return relative_path.with_name(texture_family_name(relative_path)).as_posix()


def pixel_difference(anchor: Image.Image, member: Image.Image) -> np.ndarray | None:
    """Boolean mask of the pixels where two sources differ, or None when their sizes differ."""
    if anchor.size != member.size:
        return None
    first = np.asarray(anchor.convert("RGBA"), dtype=np.int16).copy()
    second = np.asarray(member.convert("RGBA"), dtype=np.int16).copy()
    # Colour hidden under full transparency is not a difference.
    first[first[..., 3] == 0] = 0
    second[second[..., 3] == 0] = 0
    return np.abs(first - second).max(axis=2) > PIXEL_DIFFERENCE_TOLERANCE


def source_difference(anchor: Image.Image, member: Image.Image) -> np.ndarray | None:
    """Boolean mask of the pixels where two sources differ, or None when they cannot be variants of each other."""
    differs = pixel_difference(anchor, member)
    if differs is None:
        return None
    first, second = np.asarray(anchor.convert("RGBA")), np.asarray(member.convert("RGBA"))
    visible = (first[..., 3] > 0) | (second[..., 3] > 0)
    if not visible.any() or float(differs.sum()) / float(visible.sum()) > MAX_VARIANT_DIFFERENCE:
        return None
    return differs


def cluster_variants(sources: dict[Path, Image.Image]) -> list[tuple[Path, dict[Path, np.ndarray]]]:
    """Greedy leader clustering in path order: each anchor collects the later members that are close to it."""
    remaining = sorted(sources)
    clusters: list[tuple[Path, dict[Path, np.ndarray]]] = []
    while remaining:
        anchor, candidates = remaining[0], remaining[1:]
        members: dict[Path, np.ndarray] = {}
        for candidate in candidates:
            difference = source_difference(sources[anchor], sources[candidate])
            if difference is not None:
                members[candidate] = difference
        if members:
            clusters.append((anchor, members))
        remaining = [path for path in candidates if path not in members]
    return clusters


def blend_onto_anchor(anchor_output: Image.Image, member_output: Image.Image, difference: np.ndarray) -> Image.Image:
    """The anchor's drawing everywhere, with the member's own drawing where its source differs from the anchor."""
    size = anchor_output.size
    pixel_scale = max(size[0] / difference.shape[1], size[1] / difference.shape[0])
    mask = cv2.resize(difference.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    width = max(1, int(round(pixel_scale * DIFFERENCE_GROW_PER_SOURCE_PIXEL))) * 2 + 1
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))).astype(np.float32)
    mask = cv2.GaussianBlur(mask, (0, 0), max(0.5, pixel_scale * DIFFERENCE_FEATHER_PER_SOURCE_PIXEL))[..., None]
    anchor_pixels = np.asarray(anchor_output.convert("RGBA"), dtype=np.float32)
    member_pixels = np.asarray(member_output.convert("RGBA").resize(size, Image.Resampling.LANCZOS), dtype=np.float32)
    blended = anchor_pixels * (1.0 - mask) + member_pixels * mask
    return Image.fromarray(np.clip(np.rint(blended), 0, 255).astype(np.uint8), mode="RGBA")


def _is_static(source_path: Path) -> bool:
    return not Path(f"{source_path}.mcmeta").is_file()


def harmonise_pack(
    pack_root: Path,
    sources: dict[Path, Path],
    reference_root: Path | None,
    normal_strength: float = 2.0,
) -> int:
    """Harmonise every variant group whose members were all generated into ``pack_root``; returns members changed."""
    groups: dict[str, dict[Path, Path]] = defaultdict(dict)
    for relative_path, source_path in sources.items():
        referenced = reference_root is not None and (reference_root / relative_path).is_file()
        generated = (pack_root / relative_path).is_file() and not referenced
        if generated and "/textures/block/" in relative_path.as_posix() and _is_static(source_path):
            groups[variant_group_key(relative_path)][relative_path] = source_path
    changed = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        images = {relative_path: Image.open(source_path).convert("RGBA") for relative_path, source_path in group.items()}
        for anchor, members in cluster_variants(images):
            for member, difference in members.items():
                changed += harmonise_member(pack_root, anchor, member, difference, reference_root, normal_strength)
    return changed


def harmonise_member(
    pack_root: Path,
    anchor: Path,
    member: Path,
    difference: np.ndarray,
    reference_root: Path | None,
    normal_strength: float = 2.0,
) -> bool:
    """Rebuild one generated member onto its anchor's drawing (see ``blend_onto_anchor``) and regenerate its maps.

    Returns False when the member was already harmonised or its size differs from the anchor's.
    """
    with Image.open(pack_root / anchor) as image:
        anchor_output = image.convert("RGBA")
    member_path = pack_root / member
    with Image.open(member_path) as image:
        already_harmonised = ANCHOR_MARKER in image.info
        member_output = image.convert("RGBA")
    if already_harmonised or member_output.size != anchor_output.size:
        return False
    blended = blend_onto_anchor(anchor_output, member_output, difference)
    if anchor_output.getchannel("A").getextrema() == (255, 255):
        blended = blended.convert("RGB")
    marker = PngInfo()
    marker.add_text(ANCHOR_MARKER, anchor.as_posix())
    save_image_atomic(blended, member_path, optimize=True, pnginfo=marker)
    generate_for_texture(member_path, pack_root, reference_root, normal_strength, overwrite=True)
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--reference-root", type=Path, default=Path("texture"))
    parser.add_argument("--normal-strength", type=float, default=2.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    changed = harmonise_pack(
        args.pack_root.resolve(),
        discover_textures(args.source_root.resolve()),
        args.reference_root.resolve(),
        args.normal_strength,
    )
    print(f"Variants harmonised: changed={changed}", flush=True)


if __name__ == "__main__":
    main()
