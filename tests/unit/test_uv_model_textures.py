import json
import struct
import sys
import zipfile
import zlib
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import uv_model_textures
from uv_model_textures import find_uv_model_textures, is_uv_model_texture


def png(width: int, height: int) -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")


def make_jars(root: Path) -> Path:
    jars = root / "mods"
    jars.mkdir()
    with zipfile.ZipFile(jars / "arms.jar", "w") as jar:
        models = "assets/arms/models/item"
        jar.writestr(f"{models}/hammer.json", json.dumps({"textures": {"0": "arms:item/hammer", "particle": "arms:item/hammer"}, "elements": [{"from": [0, 0, 0]}]}))
        jar.writestr("assets/arms/models/block/stairs.json", json.dumps({"textures": {"all": "arms:block/plank"}, "elements": [{"from": [0, 0, 0]}]}))
        jar.writestr(f"{models}/sword.json", json.dumps({"parent": "minecraft:item/handheld", "textures": {"layer0": "arms:item/sword"}}))
        jar.writestr(f"{models}/lute.json", json.dumps({"parent": "arms:item/lute_model"}))
        jar.writestr(f"{models}/lute_model.json", json.dumps({"textures": {"0": "arms:item/lute"}, "elements": [{"from": [0, 0, 0]}]}))
        for name, size in {"hammer": 64, "hammer_e": 64, "sword": 16, "sword_e": 16, "lute": 32, "lute_inventory": 16}.items():
            jar.writestr(f"assets/arms/textures/item/{name}.png", png(size, size))
        # A GeckoLib model: its texture is chosen in code, so it is matched by name and by size.
        jar.writestr("assets/arms/geo/pistol.geo.json", json.dumps({"minecraft:geometry": [{"description": {"texture_width": 128, "texture_height": 128}}]}))
        jar.writestr("assets/arms/textures/item/gold_pistol_texture.png", png(128, 128))
        jar.writestr("assets/arms/textures/item/pistol_icon.png", png(16, 16))
    return jars


def test_skins_of_models_with_elements_are_found_through_their_parents(tmp_path: Path) -> None:
    found = find_uv_model_textures(make_jars(tmp_path))

    assert "assets/arms/textures/item/hammer.png" in found
    assert "assets/arms/textures/item/lute.png" in found
    assert "assets/arms/textures/item/sword.png" not in found  # a flat sprite model
    assert "assets/arms/textures/block/plank.png" not in found  # a tile used by a model with elements stays a tile
    assert "assets/arms/textures/item/lute_inventory.png" not in found


def test_a_companion_layer_is_a_skin_only_when_large_enough_and_the_same_size(tmp_path: Path) -> None:
    found = find_uv_model_textures(make_jars(tmp_path))

    assert "assets/arms/textures/item/hammer_e.png" in found
    assert "assets/arms/textures/item/sword_e.png" not in found  # 16 px: an icon layer


def test_geckolib_textures_are_matched_by_name_and_size(tmp_path: Path) -> None:
    found = find_uv_model_textures(make_jars(tmp_path))

    assert "assets/arms/textures/item/gold_pistol_texture.png" in found
    assert "assets/arms/textures/item/pistol_icon.png" not in found  # right name, wrong size


def test_the_manifest_decides_which_textures_render_as_atlases(tmp_path: Path, monkeypatch) -> None:
    import atlas_rendering
    from atlas_rendering import is_atlas_texture

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(["assets/arms/textures/item/hammer.png"]))
    uv_model_textures._manifest.cache_clear()
    islands = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    hammer, sword = Path("assets/arms/textures/item/hammer.png"), Path("assets/arms/textures/item/sword.png")

    monkeypatch.setattr(atlas_rendering, "is_uv_model_texture", lambda path: is_uv_model_texture(path, manifest))

    assert is_uv_model_texture(hammer, manifest)
    assert not is_uv_model_texture(sword, manifest)
    assert is_atlas_texture(hammer, islands)  # an item that is a model skin renders as an atlas
    assert not is_atlas_texture(sword, islands)
