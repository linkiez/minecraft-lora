"""Render textures with Qwen-Image-2.1 through ComfyUI, keeping the alpha channel end to end.

Qwen-Image-2.1 has an RGBA VAE: the source goes in with its transparency and the drawing comes back with its own
alpha, so cutouts need no key colour. The 16 px source is first enlarged by an upscale model inside the workflow
(`configs/qwen_image_2_1_edit.json`); from the raw pixel grid the model copies square pixels.
"""

from __future__ import annotations

import copy
import uuid
from pathlib import Path

from PIL import Image

from purebdcraft_creative import deterministic_seed, texture_category
from qwen_comfy_renderer import ComfyRenderer

INPUT_NODE, PROMPT_NODE, SAMPLER_NODE, SAVE_NODE = "6", "8", "9", "11"
CACHE_NODE, STYLE_LORA_NODE = "3", "30"
REFERENCE_LOAD_NODE, REFERENCE_ALPHA_NODE = "40", "41"
INPUT_SUBFOLDER = "resourcepack_batch"
NO_PIXEL_ART = "No pixel art, no square pixels, no dithering, no text, no border."
# Later frames of an item sequence see the first frame's drawing; they keep their own pose and copy its look.
SEQUENCE_REFERENCE = (
    "<image2> is the same item in another state, already redrawn: draw <image1> with exactly the same style, "
    "colours, materials, outline thickness and shading, so both look like frames of one animation, but keep the "
    "pose and details of <image1>."
)
CATEGORY_BODIES = {
    "item": (
        "Redesign <image1>, the Minecraft item icon named {name}, as a polished hand-drawn cartoon game icon in the "
        "PureBDCraft style: bold dark contour, smooth antialiased curves, cel shading and clean highlights. Keep the "
        "same object, colours, orientation and outline. Draw the icon a little smaller, centred, with an empty "
        "transparent margin on every side: nothing touches the edges of the image."
    ),
    "block": (
        # Asking to keep every shape "at the same size" made the model copy the source's pixel grid on blocks.
        "Repaint <image1>, the Minecraft block texture named {name}, as a high-resolution hand-painted cartoon game "
        "texture in the PureBDCraft style: smooth curved shapes, clean antialiased lines, soft cel shading. It is a "
        "flat texture seen straight on, not an object. Keep the same layout and colours, but redraw every shape with "
        "smooth outlines instead of the square pixels of the low-resolution original."
    ),
    "particle": (
        "Redesign <image1>, the Minecraft particle sprite named {name}, as a clean hand-drawn cartoon effect sprite "
        "in the PureBDCraft style. Keep the same shape, colours, position and size."
    ),
    "environment": (
        "Redesign <image1>, the Minecraft environment texture named {name}, as a polished hand-drawn cartoon game "
        "texture in the PureBDCraft style, keeping its layout, colours and orientation."
    ),
}


def qwen21_prompt(relative_path: Path, transparent: bool, referenced: bool = False) -> str:
    """Edit instruction for one texture; transparent sources use the RGBA wording the model was trained on.

    ``referenced`` adds the instruction to match the style reference sent as ``<image2>``.
    """
    name = relative_path.stem.split("__", 1)[0].replace("_", " ").replace("-", " ")
    body = CATEGORY_BODIES.get(texture_category(relative_path) or "", CATEGORY_BODIES["block"]).format(name=name)
    if referenced:
        body = f"{body} {SEQUENCE_REFERENCE}"
    if transparent:
        return (
            f"This is an RGBA image with transparency. {body} {NO_PIXEL_ART} "
            "The image has alpha channel and the background is transparent."
        )
    return f"{body} The texture is seamless and fills the whole frame. {NO_PIXEL_ART}"


def build_qwen21_workflow(template: dict, input_name: str, prompt: str, output_prefix: str, seed: int, steps: int) -> dict:
    """Copy of the template with this texture's input, prompt, seed, steps and output prefix."""
    workflow = copy.deepcopy(template)
    nodes = workflow["prompt"]
    nodes[INPUT_NODE]["inputs"]["image"] = input_name
    nodes[PROMPT_NODE]["inputs"]["prompt"] = prompt
    nodes[SAMPLER_NODE]["inputs"]["seed"] = seed
    nodes[SAMPLER_NODE]["inputs"]["steps"] = steps
    nodes[SAVE_NODE]["inputs"]["filename_prefix"] = output_prefix
    return workflow


def with_reference_image(template: dict, input_name: str) -> dict:
    """Copy of the template that also sends ``input_name`` (an RGBA drawing) to the text encoder as ``<image2>``."""
    workflow = copy.deepcopy(template)
    nodes = workflow["prompt"]
    nodes[REFERENCE_LOAD_NODE] = {"class_type": "LoadImage", "inputs": {"image": input_name}}
    nodes[REFERENCE_ALPHA_NODE] = {
        "class_type": "JoinImageWithAlpha",
        "inputs": {"image": [REFERENCE_LOAD_NODE, 0], "alpha": [REFERENCE_LOAD_NODE, 1]},
    }
    nodes[PROMPT_NODE]["inputs"]["images.image_2"] = [REFERENCE_ALPHA_NODE, 0]
    return workflow


def with_style_lora(template: dict, lora_name: str, strength: float) -> dict:
    """Copy of the template with a style LoRA chained between the speed LoRA and the model cache.

    Parameters
    ----------
    template : dict
        Qwen-Image-2.1 workflow (``configs/qwen_image_2_1_edit.json``).
    lora_name : str
        LoRA file name inside ComfyUI's ``models/loras``.
    strength : float
        Model strength of the style LoRA.

    Returns
    -------
    dict
        A new workflow; the template is left untouched.
    """
    workflow = copy.deepcopy(template)
    nodes = workflow["prompt"]
    style_id = STYLE_LORA_NODE
    nodes[style_id] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": nodes[CACHE_NODE]["inputs"]["model"], "lora_name": lora_name, "strength_model": strength},
    }
    nodes[CACHE_NODE]["inputs"]["model"] = [style_id, 0]
    return workflow


class Qwen21Renderer:
    """Renders one frame; returns the model's RGBA drawing.

    The prompt argument is ignored: the instruction is built from the texture path in ``frame_key`` so every path
    of the processing pipeline sends the same Qwen-Image-2.1 wording. ``style_loras`` maps a texture category to the
    style LoRA chained for it (see ``with_style_lora``); categories without one render zero-shot.
    """

    def __init__(
        self,
        api_url: str,
        comfy_root: Path,
        template: dict,
        steps: int = 4,
        style_loras: dict[str, str] | None = None,
        style_strength: float = 1.0,
    ) -> None:
        self.client = ComfyRenderer(api_url, comfy_root, {"prompt": {}}, steps=steps, lora_strength=0.0, category_loras={})
        self.comfy_root = comfy_root
        self.template = template
        self.category_templates = {
            category: with_style_lora(template, lora_name, style_strength)
            for category, lora_name in (style_loras or {}).items()
        }
        self.steps = steps
        (comfy_root / "input" / INPUT_SUBFOLDER).mkdir(parents=True, exist_ok=True)

    def wait_until_ready(self) -> None:
        self.client.wait_until_ready()

    def __call__(
        self,
        frame: Image.Image,
        prompt: str,
        frame_key: str,
        seed_key: str | None = None,
        reference: Image.Image | None = None,
    ) -> Image.Image:
        """Render ``frame``; ``reference`` is an already drawn frame of the same sequence to match in style."""
        rgba = frame.convert("RGBA")
        relative_path = Path(frame_key.split("__frame_", 1)[0])
        transparent = rgba.getchannel("A").getextrema()[0] < 255
        name = f"{uuid.uuid4().hex}.png"
        staging = self.comfy_root / "input" / INPUT_SUBFOLDER
        staged = [staging / name]
        produced: Path | None = None
        try:
            rgba.save(staged[0])
            template = self.category_templates.get(texture_category(relative_path) or "", self.template)
            if reference is not None:
                staged.append(staging / f"{name[:-4]}_reference.png")
                reference.convert("RGBA").save(staged[1])
                template = with_reference_image(template, f"{INPUT_SUBFOLDER}/{staged[1].name}")
            workflow = build_qwen21_workflow(
                template,
                f"{INPUT_SUBFOLDER}/{name}",
                qwen21_prompt(relative_path, transparent, referenced=reference is not None),
                f"{INPUT_SUBFOLDER}/{name[:-4]}",
                deterministic_seed(seed_key or frame_key),
                self.steps,
            )
            result = self.client.wait_for_history(self.client.request_json("/prompt", workflow)["prompt_id"])
            info = result["outputs"][SAVE_NODE]["images"][0]
            produced = self.comfy_root / "output" / info.get("subfolder", "") / info["filename"]
            with Image.open(produced) as opened:
                return opened.convert("RGBA")
        finally:
            for path in staged:
                path.unlink(missing_ok=True)
            if produced is not None:
                produced.unlink(missing_ok=True)
