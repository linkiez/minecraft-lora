"""Turn a (plain texture, reference texture) pair into what the model sees at generation time.

The LoRA has to learn the same task the batch asks of it: cutouts arrive flattened on a key colour with the cutout
prompt, transparent blocks arrive flattened on their material colour, everything else arrives as is with the
category prompt. Training on raw RGBA instead shows the model whatever colour hides under transparent pixels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from purebdcraft_creative import prompt_for, texture_category
from qwen21_renderer import qwen21_prompt
from qwen_cutout_keying import choose_key_colour, cutout_prompt, flatten_on_key, is_cutout, keeps_source_outline, solidify
from texture_frames import flatten_on_colour, material_colour


@dataclass(frozen=True)
class TrainingPair:
    """Control image, target image and caption of one training sample."""

    control: Image.Image
    target: Image.Image
    caption: str


def target_scale(control: Image.Image, target: Image.Image) -> float:
    """How many times wider the reference texture is than the plain one (1.0 means same-resolution pixel art)."""
    return target.width / max(1, control.width)


def _is_keyed(category: str | None, control: Image.Image) -> bool:
    if not is_cutout(control):
        return False
    return category == "item" or (category == "block" and not keeps_source_outline(control))


def inference_view(relative_path: Path, control: Image.Image, target: Image.Image) -> TrainingPair:
    """Build the training sample for one frame exactly as the generation batch would present it.

    Parameters
    ----------
    relative_path : Path
        Pack-relative texture path; decides the category and the texture name in the caption.
    control, target : Image.Image
        One frame of the plain texture and of the reference texture.

    Returns
    -------
    TrainingPair
        RGB control and target images and the caption.
    """
    # Palette PNGs carry transparency without an alpha band; the batch loads sources as RGBA too.
    control, target = control.convert("RGBA"), target.convert("RGBA")
    category = texture_category(relative_path)
    if _is_keyed(category, control):
        solid_control = solidify(control)
        key = choose_key_colour(solid_control)
        caption = cutout_prompt(relative_path.stem.replace("_", " "), key, category)
        return TrainingPair(flatten_on_key(solid_control, key), flatten_on_key(solidify(target), key), caption)
    lowest = control.convert("RGBA").getchannel("A").getextrema()[0]
    if category == "block" and lowest < 255:
        colour = material_colour(control)
        control_rgb = flatten_on_colour(control, colour).convert("RGB")
        return TrainingPair(control_rgb, flatten_on_colour(target, colour).convert("RGB"), prompt_for(relative_path))
    return TrainingPair(control.convert("RGB"), target.convert("RGB"), prompt_for(relative_path))


def native_alpha_view(relative_path: Path, control: Image.Image, target: Image.Image) -> TrainingPair:
    """Build the training sample as the Qwen-Image-2.1 batch presents it (RGBA kept end to end).

    Cutouts that draw their own outline go in as RGBA with the transparent-background prompt; other transparent
    blocks (UV sheets, dense surfaces) are flattened on their material colour first, as ``block_conditioning_frame``
    does; everything else goes in as is. The caption is the exact prompt ``Qwen21Renderer`` sends.
    """
    control, target = control.convert("RGBA"), target.convert("RGBA")
    is_block = texture_category(relative_path) == "block"
    own_outline = is_cutout(control) and not (is_block and keeps_source_outline(control))
    if is_block and not own_outline and control.getchannel("A").getextrema()[0] < 255:
        colour = material_colour(control)
        control, target = flatten_on_colour(control, colour), flatten_on_colour(target, colour)
    transparent = control.getchannel("A").getextrema()[0] < 255
    return TrainingPair(control, target, qwen21_prompt(relative_path, transparent))
