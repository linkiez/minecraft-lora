"""Pull a generated block texture back towards its source's colour and value layout."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from resourcepack_layout import target_size
from texture_frames import rgb_with_transparency_bleed

CUTOUT_EDGE_BLUR_PER_PIXEL = 0.3
CUTOUT_EDGE_STEEPNESS = 12.0

SOURCE_GUIDE_BLUR_PER_PIXEL = 0.6
SOURCE_GUIDE_MIX = 0.15
SOURCE_GUIDE_MIX_ANIMATED = 0.12
LOW_FREQUENCY_ANCHOR = 0.6
LOW_FREQUENCY_RADIUS_PER_PIXEL = 0.75
GRAYSCALE_CHANNEL_TOLERANCE = 2


def source_block_reference_frame(frame: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Upscale the source as a smooth colour guide, so its pixel grid is never imprinted on the output."""
    upscaled = rgb_with_transparency_bleed(frame.convert("RGBA")).convert("RGB").resize(size, Image.Resampling.BICUBIC)
    pixel_scale = max(size[0] / max(1, frame.width), size[1] / max(1, frame.height))
    return upscaled.filter(ImageFilter.GaussianBlur(radius=max(1.0, pixel_scale * SOURCE_GUIDE_BLUR_PER_PIXEL)))


def anchor_low_frequency_to_source(generated: Image.Image, source_guide: Image.Image, pixel_scale: float) -> Image.Image:
    """Shift the local mean colour of the generated image towards the source, keeping its sharp detail.

    The model's drawing carries the detail; the source decides which colour and value belongs where. Only the
    difference between the low-pass versions is applied, so no detail is blurred and no source pixel grid
    is imprinted.
    """
    radius = max(2.0, pixel_scale * LOW_FREQUENCY_RADIUS_PER_PIXEL)
    low_generated = np.asarray(generated.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    low_source = np.asarray(source_guide.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
    detailed = np.asarray(generated, dtype=np.float32) + (low_source - low_generated) * LOW_FREQUENCY_ANCHOR
    return Image.fromarray(np.clip(detailed, 0.0, 255.0).astype(np.uint8), mode="RGB")


def align_block_luminance_structure(
    generated_rgb: Image.Image,
    source_guide: Image.Image,
    animated: bool,
) -> Image.Image:
    source_luma = np.asarray(source_guide.convert("L"), dtype=np.float32) / 255.0
    generated = np.asarray(generated_rgb.convert("RGB"), dtype=np.float32)
    factor = 0.78 + source_luma[..., None] * (0.34 if animated else 0.42)
    return Image.fromarray(np.clip(generated * factor, 0.0, 255.0).astype(np.uint8), mode="RGB")


def finish_creative_block_quality(image: Image.Image, animated: bool) -> Image.Image:
    rgb = ImageEnhance.Contrast(image.convert("RGB")).enhance(1.06 if animated else 1.1)
    return rgb.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110 if animated else 130, threshold=2))


def is_grayscale_source(frame: Image.Image) -> bool:
    """Grayscale sources are tinted by the game at runtime, so any hue added to them would corrupt the tint."""
    rgb = np.asarray(frame.convert("RGB"), dtype=np.int16)
    return int(np.abs(rgb - rgb.mean(axis=2, keepdims=True)).max()) <= GRAYSCALE_CHANNEL_TOLERANCE


def refine_block_definition(
    image: Image.Image,
    source: Image.Image,
    resolution: int,
    animated: bool,
) -> Image.Image:
    """Pull the generated block back towards the source colour/value layout without hard source edges."""
    size = target_size(source.size, resolution)
    base_rgba = image.convert("RGBA")
    source_guide = source_block_reference_frame(source, size)
    pixel_scale = max(size[0] / max(1, source.width), size[1] / max(1, source.height))
    anchored_rgb = anchor_low_frequency_to_source(base_rgba.convert("RGB"), source_guide, pixel_scale)
    structured_rgb = align_block_luminance_structure(anchored_rgb, source_guide, animated)
    guided_rgb = Image.blend(structured_rgb, source_guide, SOURCE_GUIDE_MIX_ANIMATED if animated else SOURCE_GUIDE_MIX)
    refined_rgb = finish_creative_block_quality(guided_rgb, animated)
    if is_grayscale_source(source):
        refined_rgb = refined_rgb.convert("L").convert("RGB")
    output = refined_rgb.convert("RGBA")
    output.putalpha(base_rgba.getchannel("A"))
    return cleanup_transparent_rgb(output)


def cleanup_transparent_rgb(image: Image.Image) -> Image.Image:
    rgba = np.array(image.convert("RGBA"), dtype=np.float32)
    alpha = rgba[:, :, 3:4]
    semi = (alpha > 0) & (alpha < 255)
    if np.any(semi):
        restored = (rgba[:, :, :3] - (255.0 - alpha)) * (255.0 / np.maximum(alpha, 1.0))
        rgba[:, :, :3] = np.where(semi, np.clip(restored, 0.0, 255.0), rgba[:, :, :3])
    rgba[:, :, :3] = np.where(alpha == 0, 0.0, rgba[:, :, :3])
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def upscaled_source_alpha(frame: Image.Image, size: tuple[int, int]) -> Image.Image | None:
    """Upscale the source alpha; cutout (binary) masks get smooth antialiased edges instead of pixel stairs."""
    if "A" not in frame.getbands():
        return None
    alpha = frame.getchannel("A")
    upscaled = alpha.resize(size, Image.Resampling.BICUBIC)
    if sum(alpha.histogram()[1:255]) > 0:
        return upscaled
    pixel_scale = max(size[0] / max(1, frame.width), size[1] / max(1, frame.height))
    smoothed = upscaled.filter(ImageFilter.GaussianBlur(radius=max(0.5, pixel_scale * CUTOUT_EDGE_BLUR_PER_PIXEL)))
    return smoothed.point(lambda value: max(0, min(255, int((value - 128) * CUTOUT_EDGE_STEEPNESS + 128))))
