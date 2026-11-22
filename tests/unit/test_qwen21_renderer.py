import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen21_renderer import Qwen21Renderer, build_qwen21_workflow, qwen21_prompt, with_style_lora

TEMPLATE = json.loads((Path(__file__).resolve().parents[2] / "configs/qwen_image_2_1_edit.json").read_text())


def test_prompt_asks_for_transparency_only_when_the_source_has_it() -> None:
    icon = qwen21_prompt(Path("assets/mod/textures/item/ruby_sword.png"), transparent=True)
    block = qwen21_prompt(Path("assets/mod/textures/block/oak_planks.png"), transparent=False)

    assert "RGBA" in icon and "ruby sword" in icon and "icon" in icon
    assert "RGBA" not in block and "oak planks" in block and "seamless" in block
    assert "pixel art" in icon and "pixel art" in block


def test_workflow_receives_image_prompt_seed_steps_and_output_prefix() -> None:
    workflow = build_qwen21_workflow(TEMPLATE, "batch/a.png", "restyle", "batch/out_a", seed=7, steps=4)

    nodes = workflow["prompt"]
    assert nodes["6"]["inputs"]["image"] == "batch/a.png"
    assert nodes["8"]["inputs"]["prompt"] == "restyle"
    assert nodes["9"]["inputs"]["seed"] == 7 and nodes["9"]["inputs"]["steps"] == 4
    assert nodes["11"]["inputs"]["filename_prefix"] == "batch/out_a"
    assert TEMPLATE["prompt"]["6"]["inputs"]["image"] != "batch/a.png"  # template untouched


def test_renderer_sends_rgba_and_builds_its_prompt_from_the_texture_path(tmp_path: Path) -> None:
    renderer = Qwen21Renderer("http://example.test", tmp_path, TEMPLATE, steps=4)
    sent: list[dict] = []
    output = tmp_path / "output" / "result.png"
    output.parent.mkdir(parents=True)

    def request_json(path: str, payload: dict | None = None) -> dict:
        sent.append(payload or {})
        staged = tmp_path / "input" / payload["prompt"]["6"]["inputs"]["image"]
        assert Image.open(staged).mode == "RGBA"
        return {"prompt_id": "p"}

    def wait_for_history(_: str) -> dict:
        Image.new("RGBA", (32, 32), (10, 20, 30, 0)).save(output)
        return {"outputs": {"11": {"images": [{"filename": "result.png"}]}}}

    renderer.client.request_json = request_json
    renderer.client.wait_for_history = wait_for_history
    frame = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    frame.putpixel((8, 8), (200, 0, 0, 255))

    result = renderer(frame, "ignored", "assets/mod/textures/item/gem.png__frame_0000", None)

    assert result.mode == "RGBA"
    assert "gem" in sent[0]["prompt"]["8"]["inputs"]["prompt"] and "RGBA" in sent[0]["prompt"]["8"]["inputs"]["prompt"]
    assert not output.exists()


def test_style_lora_is_chained_after_the_speed_lora() -> None:
    template = json.loads(Path("configs/qwen_image_2_1_edit.json").read_text(encoding="utf-8"))

    workflow = with_style_lora(template, "minecraft-item.safetensors", 0.8)

    nodes = workflow["prompt"]
    style = next(node for node in nodes.values() if node["inputs"].get("lora_name") == "minecraft-item.safetensors")
    style_id = next(key for key, node in nodes.items() if node is style)
    assert style["inputs"]["model"] == ["2", 0] and style["inputs"]["strength_model"] == 0.8
    assert nodes["3"]["inputs"]["model"] == [style_id, 0]
    assert "lora_name" not in template["prompt"]["3"]["inputs"] and template["prompt"]["3"]["inputs"]["model"] == ["2", 0]


def test_renderer_applies_the_style_lora_of_the_texture_category(tmp_path: Path) -> None:
    renderer = Qwen21Renderer(
        "http://example.test", tmp_path, TEMPLATE, steps=4, style_loras={"item": "item.safetensors"}, style_strength=0.9
    )
    sent: list[dict] = []
    output = tmp_path / "output" / "result.png"
    output.parent.mkdir(parents=True)

    def request_json(path: str, payload: dict | None = None) -> dict:
        sent.append(payload or {})
        return {"prompt_id": "p"}

    def wait_for_history(_: str) -> dict:
        Image.new("RGBA", (32, 32)).save(output)
        return {"outputs": {"11": {"images": [{"filename": "result.png"}]}}}

    renderer.client.request_json = request_json
    renderer.client.wait_for_history = wait_for_history
    frame = Image.new("RGBA", (16, 16), (90, 90, 90, 255))

    renderer(frame, "", "assets/mod/textures/item/gem.png", None)
    renderer(frame, "", "assets/mod/textures/block/stone.png", None)

    item_loras = [n["inputs"] for n in sent[0]["prompt"].values() if n["inputs"].get("lora_name") == "item.safetensors"]
    assert item_loras == [{"model": ["2", 0], "lora_name": "item.safetensors", "strength_model": 0.9}]
    assert all(n["inputs"].get("lora_name") != "item.safetensors" for n in sent[1]["prompt"].values())


def test_block_prompt_asks_to_redraw_the_square_pixels_smoothly() -> None:
    prompt = qwen21_prompt(Path("assets/mod/textures/block/jukebox_side.png"), transparent=False)

    assert "smooth outlines instead of the square pixels" in prompt and "jukebox side" in prompt


def test_item_and_book_prompts_do_not_ask_for_a_margin_or_a_smaller_drawing() -> None:
    """A margin request made the model zoom the object out (a quiver at 89 % of its size); keep the source's size."""
    for path in ("assets/mod/textures/item/sword.png", "assets/mod/textures/item/enchanted_book_fire.png"):
        prompt = qwen21_prompt(Path(path), transparent=True)

        assert "margin" not in prompt and "smaller" not in prompt and "touches the edges" not in prompt


def test_entity_prompt_describes_a_uv_atlas_not_a_seamless_tile() -> None:
    prompt = qwen21_prompt(Path("assets/minecraft/textures/entity/cat/red.png"), transparent=False)

    assert "UV" in prompt and "red" in prompt and "seamless" not in prompt


def test_prompt_body_can_be_overridden_per_category() -> None:
    bodies = {"item": "Paint <image1>, the {name}, in watercolour."}

    prompt = qwen21_prompt(Path("assets/mod/textures/item/ruby_sword.png"), transparent=True, bodies=bodies)
    block = qwen21_prompt(Path("assets/mod/textures/block/stone.png"), transparent=False, bodies=bodies)

    assert "watercolour" in prompt and "ruby sword" in prompt
    assert "watercolour" not in block and "PureBDCraft" in block


def test_generic_textures_get_their_own_body_and_a_body_can_be_forced() -> None:
    generic = qwen21_prompt(Path("assets/mod/textures/mob_effect/haste.png"), transparent=True)
    forced = qwen21_prompt(Path("assets/mod/textures/models/armor/robe.png"), transparent=False, category="atlas")

    assert "PureBDCraft" in generic and "block texture" not in generic
    assert "UV" in forced and "seamless" not in forced


def test_particle_prompt_asks_for_smooth_curves_instead_of_pixel_steps() -> None:
    prompt = qwen21_prompt(Path("assets/mod/textures/particle/spark.png"), transparent=True)

    assert "stair-stepped pixel edges" in prompt and "no dark outline" in prompt and "spark" in prompt


def test_enchanted_books_get_a_prompt_that_keeps_a_rigid_book_shape() -> None:
    in_folder = qwen21_prompt(Path("assets/mod/textures/item/enchanted_book/speed.png"), transparent=True)
    by_name = qwen21_prompt(Path("assets/mod/textures/item/enchanted_book_fire.png"), transparent=True)
    sword = qwen21_prompt(Path("assets/mod/textures/item/sword.png"), transparent=True)

    assert "book" in in_folder and "emblem" in in_folder and "emblem" in by_name
    assert "emblem" not in sword


def test_enchanted_book_prompt_names_the_cover_colour_of_the_source() -> None:
    path = Path("assets/mod/textures/item/enchanted_book/speed.png")

    prompt = qwen21_prompt(path, transparent=True, cover="purple")

    assert "The cover is purple" in prompt
    assert "The cover is" not in qwen21_prompt(Path("assets/mod/textures/item/sword.png"), True, cover="purple")


def test_atlas_prompt_forbids_adding_faces_that_the_source_does_not_have() -> None:
    prompt = qwen21_prompt(Path("assets/minecraft/textures/entity/signs/hanging/oak.png"), transparent=False)

    assert "do not add faces" in prompt and "only where <image1> has them" in prompt


def test_prompt_gives_the_mod_and_folder_context_and_splits_the_name_into_words() -> None:
    prompt = qwen21_prompt(Path("assets/minecolonies/textures/entity/citizen/modern/bakerMale1_d.png"), False)

    assert "baker male 1 d" in prompt
    assert "Context: minecolonies mod, entity / citizen / modern." in prompt


def test_entity_icons_get_a_face_portrait_prompt_without_seamless_tiling() -> None:
    prompt = qwen21_prompt(Path("assets/minecolonies/textures/entity_icon/citizen/modern/bakermale1_d.png"), False)

    assert "face" in prompt and "do not draw a body" in prompt.lower()
    assert "seamless" not in prompt


def test_block_sprites_get_the_plant_prompt_but_dense_blocks_keep_the_block_prompt(tmp_path: Path) -> None:
    renderer = Qwen21Renderer("http://example.test", tmp_path, TEMPLATE, steps=4)
    prompts: list[str] = []
    output = tmp_path / "output" / "result.png"
    output.parent.mkdir(parents=True)

    def request_json(path: str, payload: dict | None = None) -> dict:
        prompts.append(payload["prompt"]["8"]["inputs"]["prompt"])
        return {"prompt_id": "p"}

    def wait_for_history(_: str) -> dict:
        Image.new("RGBA", (32, 32), (10, 20, 30, 0)).save(output)
        return {"outputs": {"11": {"images": [{"filename": "result.png"}]}}}

    renderer.client.request_json = request_json
    renderer.client.wait_for_history = wait_for_history
    sapling = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
    sapling.paste((90, 60, 30, 255), (7, 8, 9, 15))  # stem
    for x, y in ((4, 3), (10, 3), (6, 6), (9, 5), (3, 7), (11, 7)):  # scattered leaves
        sapling.paste((40, 140, 40, 255), (x, y, x + 2, y + 2))
    glass = Image.new("RGBA", (16, 16), (200, 220, 230, 120))

    renderer(sapling, "", "assets/mod/textures/block/oak_sapling.png__frame_0000", None)
    renderer(glass, "", "assets/mod/textures/block/glass.png__frame_0000", None)

    assert "leaf, petal, stem" in prompts[0]
    assert "leaf, petal, stem" not in prompts[1] and "flat texture" in prompts[1]


def test_citizen_skins_ask_for_more_definition_and_other_atlases_do_not() -> None:
    citizen = qwen21_prompt(Path("assets/minecolonies/textures/entity/citizen/default/baker_a.png"), transparent=True)
    other = qwen21_prompt(Path("assets/minecolonies/textures/entity/horse.png"), transparent=True)

    assert "ultra-sharp" in citizen and "Add detail only to what is already there" in citizen
    assert "UV map" in citizen and "do not add faces" in citizen  # still the atlas wording, with the same constraints
    assert "ultra-sharp" not in other
