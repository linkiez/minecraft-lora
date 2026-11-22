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

from colour_names import dominant_colour_name
from purebdcraft_creative import deterministic_seed, texture_category
from qwen_comfy_renderer import ComfyRenderer
from qwen_cutout_keying import keeps_source_outline
from qwen_structural_processing import is_entity_texture
from texture_groups import folder_context, is_face_icon, name_tokens

INPUT_NODE, PROMPT_NODE, SAMPLER_NODE, SAVE_NODE = "6", "8", "9", "11"
CACHE_NODE, STYLE_LORA_NODE = "3", "30"
INPUT_SUBFOLDER = "resourcepack_batch"
# Enchanted books (an ``enchanted_book`` folder or file name) have their own body; see ``CATEGORY_BODIES``.
ENCHANTED_BOOK = "enchanted_book"
# Face portraits of mob or citizen icons (``texture_groups.is_face_icon``) have their own body.
FACE_ICON = "face_icon"
# Block cutouts that keep the outline the model draws (plants, flowers); dense surfaces keep the block body.
BLOCK_SPRITE = "block_sprite"
CITIZEN_SKIN = "citizen_skin"
NO_PIXEL_ART = "No pixel art, no square pixels, no dithering, no text, no border."
CATEGORY_BODIES = {
    # No body asks for a margin or a smaller drawing: the model then shrinks the object (a quiver came back at 89 % of
    # its source size, a sleeping bag at 63 %). Without it the drawings keep the source's size and position.
    "item": (
        "Redesign <image1>, the Minecraft item icon named {name}, as a polished hand-drawn cartoon game icon in the "
        "PureBDCraft style: bold dark contour, smooth antialiased curves, cel shading and clean highlights. Keep the "
        "same object, colours, orientation and outline."
    ),
    "enchanted_book": (
        # Tuned on mod enchanted books: the item wording melted the cover and turned the emblem into a 3D object.
        "Redesign <image1>, the Minecraft enchanted book icon named {name}, as a polished hand-drawn cartoon game "
        "icon in the PureBDCraft style. It is a closed hardcover book seen from the same angle as <image1>: a firm "
        "rectangular cover with straight edges and sharp corners, a straight stack of pages, the same bookmark "
        "ribbon. The symbol on <image1> is a flat emblem printed on the cover, drawn flat on it, not a 3D object. "
        "Bold dark contour, smooth antialiased lines, cel shading. Keep the same colours, emblem, orientation and "
        "outline."
    ),
    "face_icon": (
        # Minecolonies citizen icons (entity_icon): with the generic wording the model drew a whole character in a room.
        "Redraw <image1>, the Minecraft face icon named {name}, as a polished PureBDCraft cartoon portrait: a square "
        "close-up of a blocky character's face that fills the whole image, exactly as framed in <image1>. Keep the "
        "eyes, eyebrows, mouth, skin, hair and any hat exactly where they are, with the same colours, redrawn with "
        "smooth shapes, clean lines and soft cel shading. Do not draw a body, a room, a box, a frame or a background "
        "scene; only the face fills the image."
    ),
    "block_sprite": (
        # Cutout blocks (saplings, flowers, rails): the flat-texture block wording merged their leaves into blobs.
        "Redraw <image1>, the Minecraft block sprite named {name}, as a PureBDCraft cartoon illustration: each leaf, "
        "petal, stem and twig of <image1> redrawn as a clean smooth shape with a thin darker outline and simple "
        "two-tone shading, same colours, same positions, same overall silhouette and size. Do not merge the leaves "
        "into blobs and do not add new plants or objects; the background stays transparent."
    ),
    "block": (
        # Asking to keep every shape "at the same size" made the model copy the source's pixel grid on blocks.
        "Repaint <image1>, the Minecraft block texture named {name}, as a high-resolution hand-painted cartoon game "
        "texture in the PureBDCraft style: smooth curved shapes, clean antialiased lines, soft cel shading. It is a "
        "flat texture seen straight on, not an object. Keep the same layout and colours, but redraw every shape with "
        "smooth outlines instead of the square pixels of the low-resolution original."
    ),
    "particle": (
        # Chosen by the user in tuning: the plain wording added a dark outline and kept the stair-stepped edges.
        "Redesign <image1>, the Minecraft particle sprite named {name}, as a clean hand-drawn cartoon effect sprite "
        "in the PureBDCraft style: smooth antialiased curves, soft edges and a gentle glow, no dark outline and no "
        "stair-stepped pixel edges. Keep the same shape, colours, position and size."
    ),
    "atlas": (
        # The atlas arrives opaque (islands extended into the gaps), so the model sees surfaces, not objects to outline.
        # Tuned twice: a painted variant invented fur and faces on the white masks tinted by the game, and asking for
        # "eyes, mouth, markings" put faces and creatures on hanging signs; this one only repaints what is there.
        "Repaint <image1>, the Minecraft texture atlas (UV map) named {name}, as a PureBDCraft cartoon game texture: "
        "flat bright colours, soft cel shading, smooth shapes and clean lines. It is a flat UV layout, not a picture: "
        "keep every region exactly where it is, with the same size and colours, and paint each one as the surface it "
        "already shows (skin, hair, cloth, leather, metal). Paint only what is in <image1>: do not add faces, eyes, "
        "creatures, plants or objects; eyes and markings appear only where <image1> has them. Keep exactly the same "
        "colours and materials as <image1>: do not change any hue."
    ),
    "texture": (
        # Generic graphics (effect icons, spells, paintings); the block wording made them flat tiles.
        "Redraw <image1>, the Minecraft texture named {name}, as a polished hand-drawn cartoon game graphic in the "
        "PureBDCraft style: smooth antialiased shapes, bold clean lines, cel shading. Keep exactly the same layout, "
        "shapes, colours, orientation and transparency; do not add or move anything."
    ),
    "environment": (
        "Redesign <image1>, the Minecraft environment texture named {name}, as a polished hand-drawn cartoon game "
        "texture in the PureBDCraft style, keeping its layout, colours and orientation."
    ),
}
# MineColonies citizens (8 style folders, ~3400 skins) asked for more definition. Tuned on real skins against the plain atlas
# body: "sharp" alone barely changed anything, "crisp material" overdid it (metallic sheen stripes, freckles on skin), this
# one adds fabric weave, stitching and hair strands without touching colours or layout.
CATEGORY_BODIES[CITIZEN_SKIN] = (
    CATEGORY_BODIES["atlas"]
    + " Render it as a highly detailed, ultra-sharp hand-painted texture: visible fabric weave and stitching, folds, "
    "individual hair strands, skin shading, crisp highlights and shadows, clean outlines. Add detail only to what is "
    "already there."
)


def qwen21_prompt(
    relative_path: Path,
    transparent: bool,
    bodies: dict[str, str] | None = None,
    category: str | None = None,
    cover: str | None = None,
) -> str:
    """Edit instruction for one texture; transparent sources use the RGBA wording the model was trained on.

    ``bodies`` overrides ``CATEGORY_BODIES`` for some categories (prompt tuning); ``{name}`` is the texture name.
    ``category`` forces a body (``atlas`` for UV atlases); by default entities use ``atlas``, enchanted books
    ``enchanted_book`` and the others their texture category. ``cover`` is the source's dominant colour name
    (``colour_names.dominant_colour_name``); an enchanted book states it, because the model otherwise draws brown
    leather whatever the source shows.
    """
    name = " ".join(name_tokens(relative_path.stem.split("__", 1)[0]))
    if category is None:
        category = (
            "atlas"
            if is_entity_texture(relative_path)
            else FACE_ICON
            if is_face_icon(relative_path)
            else ENCHANTED_BOOK
            if ENCHANTED_BOOK in relative_path.as_posix()
            else texture_category(relative_path) or ""
        )
    if category == "atlas" and "citizen" in relative_path.parts:
        category = CITIZEN_SKIN
    chosen = {**CATEGORY_BODIES, **(bodies or {})}
    body = chosen.get(category, chosen["block"]).format(name=name)
    if category == ENCHANTED_BOOK and cover is not None:
        body = f"{body} The cover is {cover}, as in <image1>; it is not brown leather unless <image1> is brown."
    # Where the texture lives (mod and folders) tells the model what it is: "entity / citizen / modern".
    context = folder_context(relative_path)
    if context:
        body = f"{body} Context: {context}."
    if category in ("atlas", CITIZEN_SKIN, FACE_ICON):  # not seamless tiles: they would be told to tile
        return f"{body} {NO_PIXEL_ART}"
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
    of the processing pipeline sends the same Qwen-Image-2.1 wording (``prompt_bodies`` overrides a category's body for
    prompt tuning). ``style_loras`` maps a texture category to the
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
        prompt_bodies: dict[str, str] | None = None,
    ) -> None:
        self.client = ComfyRenderer(api_url, comfy_root, {"prompt": {}}, steps=steps, lora_strength=0.0, category_loras={})
        self.comfy_root = comfy_root
        self.template = template
        self.category_templates = {
            category: with_style_lora(template, lora_name, style_strength)
            for category, lora_name in (style_loras or {}).items()
        }
        self.steps = steps
        self.prompt_bodies = prompt_bodies
        (comfy_root / "input" / INPUT_SUBFOLDER).mkdir(parents=True, exist_ok=True)

    def wait_until_ready(self) -> None:
        self.client.wait_until_ready()

    def __call__(
        self, frame: Image.Image, prompt: str, frame_key: str, seed_key: str | None = None, body: str | None = None
    ) -> Image.Image:
        """Render ``frame``; ``body`` forces a prompt body (see ``qwen21_prompt``)."""
        rgba = frame.convert("RGBA")
        relative_path = Path(frame_key.split("__frame_", 1)[0])
        transparent = rgba.getchannel("A").getextrema()[0] < 255
        if body is None and transparent and texture_category(relative_path) == "block" and not keeps_source_outline(rgba):
            body = BLOCK_SPRITE  # a cutout drawn on transparency, not a dense surface or a UV sheet
        name = f"{uuid.uuid4().hex}.png"
        staged = self.comfy_root / "input" / INPUT_SUBFOLDER / name
        produced: Path | None = None
        try:
            rgba.save(staged)
            workflow = build_qwen21_workflow(
                self.category_templates.get(texture_category(relative_path) or "", self.template),
                f"{INPUT_SUBFOLDER}/{name}",
                qwen21_prompt(relative_path, transparent, self.prompt_bodies, body, dominant_colour_name(rgba)),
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
            staged.unlink(missing_ok=True)
            if produced is not None:
                produced.unlink(missing_ok=True)
