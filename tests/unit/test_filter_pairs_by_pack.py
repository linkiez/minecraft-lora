import csv
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from filter_pairs_by_pack import filter_pairs, texture_owners


def make_pack(path: Path, members: list[str]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for member in members:
            archive.writestr(member, b"png")


def test_the_pack_applied_last_owns_a_texture(tmp_path: Path) -> None:
    make_pack(tmp_path / "a.zip", ["assets/mod/textures/item/gem.png", "assets/mod/textures/item/ore.png"])
    make_pack(tmp_path / "b.zip", ["pack/assets/mod/textures/item/gem.png"])

    owners = texture_owners(tmp_path, ["a.zip", "b.zip"])

    assert owners == {"assets/mod/textures/item/gem.png": "b.zip", "assets/mod/textures/item/ore.png": "a.zip"}


def test_filter_pairs_keeps_rows_owned_by_matching_packs(tmp_path: Path) -> None:
    pairs = tmp_path / "pairs.csv"
    with pairs.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=["rel_key", "base_path", "resource_path"])
        writer.writeheader()
        writer.writerow({"rel_key": "assets/mod/textures/item/gem.png", "base_path": "x", "resource_path": "y"})
        writer.writerow({"rel_key": "assets/mod/textures/item/ore.png", "base_path": "x", "resource_path": "y"})
    owners = {"assets/mod/textures/item/gem.png": "[128x] Mod BDCraft.zip", "assets/mod/textures/item/ore.png": "UI.zip"}

    kept = filter_pairs(pairs, tmp_path / "out.csv", owners, r"bdcraft|sphax")

    assert kept == 1
    assert "gem.png" in (tmp_path / "out.csv").read_text(encoding="utf-8")
