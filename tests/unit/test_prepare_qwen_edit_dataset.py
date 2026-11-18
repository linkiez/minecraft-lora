import csv
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_qwen_edit_training_dataset import prepare_dataset


def save_image(path: Path, size: tuple[int, int], color: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, color).save(path)


def write_pairs(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def test_prepare_dataset_creates_matching_control_target_and_caption(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    save_image(source, (16, 32), "red")
    save_image(target, (64, 128), "blue")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs,
        [{"rel_key": "assets/mod/textures/item/malachite.png", "base_path": str(source), "resource_path": str(target)}],
    )

    count, skipped = prepare_dataset(pairs, tmp_path / "dataset")

    output_target = tmp_path / "dataset/target/assets/mod/textures/item/malachite.png"
    output_control = tmp_path / "dataset/control/assets/mod/textures/item/malachite.png"
    assert (count, skipped) == (1, 0)
    assert output_target.is_file()
    assert output_control.is_file()
    assert output_target.with_suffix(".txt").read_text(encoding="utf-8").startswith("Redesign this Minecraft item")
    metadata = json.loads((tmp_path / "dataset/metadata.jsonl").read_text(encoding="utf-8"))
    assert Path(metadata["image_path"]).read_bytes() == output_target.read_bytes()
    assert Path(metadata["control_path"]).read_bytes() == output_control.read_bytes()
    assert metadata["caption"].startswith("Redesign this Minecraft item")


def test_prepare_dataset_expands_animation_frames_with_matching_names(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    save_image(source, (16, 32), "red")
    save_image(target, (16, 48), "blue")
    Path(f"{source}.mcmeta").write_text(json.dumps({"animation": {"frametime": 2}}), encoding="utf-8")
    Path(f"{target}.mcmeta").write_text(json.dumps({"animation": {"frametime": 2}}), encoding="utf-8")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs,
        [{"rel_key": "assets/mod/textures/item/gem.png", "base_path": str(source), "resource_path": str(target)}],
    )

    count, skipped = prepare_dataset(pairs, tmp_path / "dataset")

    target_names = sorted(path.name for path in (tmp_path / "dataset/target/assets/mod/textures/item").glob("*.png"))
    control_names = sorted(path.name for path in (tmp_path / "dataset/control/assets/mod/textures/item").glob("*.png"))
    assert (count, skipped) == (3, 0)
    assert target_names == ["gem__frame_0000.png", "gem__frame_0001.png", "gem__frame_0002.png"]
    assert control_names == target_names
    assert len((tmp_path / "dataset/metadata.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_prepare_dataset_uses_unique_musubi_names_for_duplicate_basenames(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    save_image(source, (16, 16), "red")
    save_image(target, (32, 32), "blue")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs,
        [
            {"rel_key": "assets/mod_a/textures/item/gem.png", "base_path": str(source), "resource_path": str(target)},
            {"rel_key": "assets/mod_b/textures/item/gem.png", "base_path": str(source), "resource_path": str(target)},
        ],
    )

    prepare_dataset(pairs, tmp_path / "dataset")

    records = [json.loads(line) for line in (tmp_path / "dataset/metadata.jsonl").read_text().splitlines()]
    image_names = [Path(record["image_path"]).name for record in records]
    control_names = [Path(record["control_path"]).name for record in records]
    assert len(set(image_names)) == 2
    assert image_names == control_names
    assert all(Path(record["image_path"]).parent.name == "musubi_target" for record in records)


def test_prepare_dataset_filters_category_and_uses_atlas_caption(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    save_image(source, (16, 16), "red")
    save_image(target, (32, 32), "blue")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs,
        [
            {
                "rel_key": "assets/mod/textures/entity/citizen.png",
                "base_path": str(source),
                "resource_path": str(target),
            },
            {
                "rel_key": "assets/mod/textures/item/gem.png",
                "base_path": str(source),
                "resource_path": str(target),
            },
        ],
    )

    count, skipped = prepare_dataset(pairs, tmp_path / "dataset", {"entity"})

    entity_caption = tmp_path / "dataset/target/assets/mod/textures/entity/citizen.txt"
    assert (count, skipped) == (1, 1)
    assert entity_caption.is_file()
    assert "UV atlas" in entity_caption.read_text(encoding="utf-8")
    assert not (tmp_path / "dataset/target/assets/mod/textures/item/gem.png").exists()


def test_prepare_dataset_skips_pairs_whose_target_is_not_upscaled_enough(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    pixel_art = tmp_path / "pixel_art.png"
    painted = tmp_path / "painted.png"
    save_image(source, (16, 16), "red")
    save_image(pixel_art, (32, 32), "blue")
    save_image(painted, (128, 128), "blue")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs,
        [
            {"rel_key": "assets/mod/textures/item/low.png", "base_path": str(source), "resource_path": str(pixel_art)},
            {"rel_key": "assets/mod/textures/item/high.png", "base_path": str(source), "resource_path": str(painted)},
        ],
    )

    count, skipped = prepare_dataset(pairs, tmp_path / "dataset", min_target_scale=4.0)

    assert (count, skipped) == (1, 1)
    assert (tmp_path / "dataset/target/assets/mod/textures/item/high.png").is_file()


def test_prepare_dataset_presents_item_cutouts_as_the_generation_batch_does(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    for path, size in ((source, 16), (target, 128)):
        frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        unit = size // 16
        frame.paste((200, 40, 40, 255), (4 * unit, 2 * unit, 12 * unit, 14 * unit))
        frame.paste((0, 0, 0, 0), (4 * unit, 2 * unit, 8 * unit, 8 * unit))
        frame.save(path)
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs, [{"rel_key": "assets/mod/textures/item/gem.png", "base_path": str(source), "resource_path": str(target)}]
    )

    prepare_dataset(pairs, tmp_path / "dataset")

    record = json.loads((tmp_path / "dataset/metadata.jsonl").read_text(encoding="utf-8"))
    control = Image.open(record["control_path"])
    target_image = Image.open(record["image_path"])
    assert control.mode == "RGB" and target_image.mode == "RGB"
    assert control.getpixel((0, 0)) == target_image.getpixel((0, 0)) != (0, 0, 0)
    assert "background is one flat solid" in record["caption"]


def test_prepare_dataset_samples_a_few_frames_of_long_animations(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    target = tmp_path / "target.png"
    save_image(source, (16, 16 * 32), "red")
    save_image(target, (64, 64 * 32), "blue")
    for path in (source, target):
        Path(f"{path}.mcmeta").write_text(json.dumps({"animation": {"frametime": 2}}), encoding="utf-8")
    pairs = tmp_path / "pairs.csv"
    write_pairs(
        pairs, [{"rel_key": "assets/mod/textures/block/water.png", "base_path": str(source), "resource_path": str(target)}]
    )

    count, _ = prepare_dataset(pairs, tmp_path / "dataset", max_frames=4)

    names = sorted(path.name for path in (tmp_path / "dataset/target/assets/mod/textures/block").glob("*.png"))
    assert count == 4
    assert names == ["water__frame_0000.png", "water__frame_0008.png", "water__frame_0016.png", "water__frame_0024.png"]


def test_prepare_dataset_for_qwen21_keeps_rgba_and_holds_out_pairs(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.csv"
    rows = []
    for index in range(6):
        source = tmp_path / f"s{index}.png"
        target = tmp_path / f"t{index}.png"
        for path, size in ((source, 16), (target, 64)):
            frame = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            unit = size // 16
            frame.paste((200, 40, 40, 255), (4 * unit, 2 * unit, 12 * unit, 14 * unit))
            frame.paste((0, 0, 0, 0), (4 * unit, 2 * unit, 8 * unit, 8 * unit))
            frame.convert("P").save(path) if index == 0 else frame.save(path)
        rows.append({"rel_key": f"assets/mod/textures/item/gem{index}.png", "base_path": str(source), "resource_path": str(target)})
    write_pairs(pairs, rows)

    count, _ = prepare_dataset(pairs, tmp_path / "dataset", model="qwen-image-2.1", holdout=2)

    records = [json.loads(line) for line in (tmp_path / "dataset/metadata.jsonl").read_text().splitlines()]
    held = list(csv.DictReader((tmp_path / "dataset/holdout.csv").open()))
    assert count == 4 and len(held) == 2
    assert {row["rel_key"] for row in held}.isdisjoint(Path(r["image_path"]).name for r in records)
    assert all(Image.open(r["control_path"]).mode == "RGBA" for r in records)
    assert all("RGBA" in r["caption"] for r in records)
