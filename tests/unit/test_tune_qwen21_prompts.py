import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from tune_qwen21_prompts import sample_textures


def test_samples_only_referenced_textures_of_the_category_reproducibly(tmp_path: Path) -> None:
    refs = tmp_path / "refs"
    discovered = {}
    for index in range(10):
        for folder in ("item", "entity"):
            relative = Path(f"assets/mod/textures/{folder}/thing_{index}.png")
            discovered[relative] = tmp_path / f"{folder}_{index}.png"
            if index % 2 == 0:
                (refs / relative).parent.mkdir(parents=True, exist_ok=True)
                (refs / relative).write_bytes(b"png")

    picked = sample_textures(discovered, "entity", refs, count=3, seed=1)

    assert len(picked) == 3 and picked == sample_textures(discovered, "entity", refs, count=3, seed=1)
    assert all(path.parts[3] == "entity" and int(path.stem[-1]) % 2 == 0 for path in picked)


def test_samples_can_be_filtered_by_name_without_needing_a_reference(tmp_path: Path) -> None:
    discovered = {
        Path("assets/a/textures/item/enchanted_book/speed.png"): tmp_path / "speed.png",
        Path("assets/a/textures/item/sword.png"): tmp_path / "sword.png",
    }

    picked = sample_textures(discovered, "item", None, count=5, seed=0, match="enchanted_book")

    assert picked == [Path("assets/a/textures/item/enchanted_book/speed.png")]
