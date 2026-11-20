import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from texture_groups import folder_context, name_tokens, texture_group

BLOCK = Path("assets/mod/textures/block")
CITIZEN = Path("assets/minecolonies/textures/entity/citizen/modern")


def test_names_split_on_snake_case_kebab_case_camel_case_and_digits() -> None:
    assert name_tokens("oak_log_top") == ["oak", "log", "top"]
    assert name_tokens("bakermale1_d") == ["bakermale", "1", "d"]
    assert name_tokens("blueIce-slab2") == ["blue", "ice", "slab", "2"]


def test_textures_sharing_a_name_prefix_with_a_sibling_form_one_group() -> None:
    siblings = ["oak_planks", "oak_log", "oak_log_top", "stone"]

    oak = {texture_group(BLOCK / f"{name}.png", siblings) for name in ("oak_planks", "oak_log", "oak_log_top")}

    assert oak == {"mod/block/oak"}
    assert texture_group(BLOCK / "stone.png", siblings) == "mod/block"  # no shared prefix: the folder is the group


def test_citizen_variants_of_one_job_share_a_group_and_other_jobs_do_not() -> None:
    siblings = ["bakermale1_d", "bakermale1_b", "bakermale2_d", "teacherfemale1_w", "teacherfemale1_a"]

    assert texture_group(CITIZEN / "bakermale1_d.png", siblings) == texture_group(CITIZEN / "bakermale2_d.png", siblings)
    assert texture_group(CITIZEN / "bakermale1_d.png", siblings) != texture_group(CITIZEN / "teacherfemale1_w.png", siblings)


def test_a_numeric_prefix_alone_does_not_make_a_group() -> None:
    assert texture_group(BLOCK / "1_glow.png", ["1_glow", "1_dark"]) == "mod/block"


def test_folder_context_names_the_mod_and_the_folders_in_words() -> None:
    assert folder_context(CITIZEN / "bakermale1_d.png") == "minecolonies mod, entity / citizen / modern"
    assert folder_context(Path("assets/minecraft/textures/block/stone.png")) == "minecraft, block"
