import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from pack_resolutions import animation_frame, build_packs, scaled_size


def make_source(root: Path) -> Path:
    source = root / "source"
    textures = source / "assets" / "mod" / "textures" / "block"
    textures.mkdir(parents=True)
    Image.new("RGBA", (1024, 1024), (200, 30, 30, 255)).save(textures / "plain.png")
    Image.new("RGBA", (1024, 1024), (30, 30, 200, 255)).save(textures / "plain_n.png")
    Image.new("RGBA", (1024, 3072), (30, 200, 30, 255)).save(textures / "water.png")
    (textures / "water.png.mcmeta").write_text(json.dumps({"animation": {"frametime": 2}}))
    Image.new("RGBA", (1024, 1024), (90, 90, 90, 255)).save(textures / "wide.png")
    (textures / "wide.png.mcmeta").write_text(json.dumps({"animation": {"width": 1024, "height": 512}}))
    Image.new("RGBA", (1024, 1024), (10, 10, 10, 255)).save(textures / "panel.png")
    (textures / "panel.png.mcmeta").write_text(json.dumps({"gui": {"scaling": {"type": "nine_slice", "width": 6, "height": 6, "border": 2}}}))
    (source / "pack.mcmeta").write_text(json.dumps({"pack": {"pack_format": 34, "description": "Test pack"}}))
    (source / ".qwen_resourcepack_batch.lock").write_text("")
    return source


def test_animation_frame_defaults_to_a_square_as_wide_as_the_texture() -> None:
    assert animation_frame({"animation": {"frametime": 2}}, 1024) == (1024, 1024)
    assert animation_frame({"animation": {"width": 1024, "height": 512}}, 1024) == (1024, 512)
    assert animation_frame({}, 1024) is None


def test_an_animation_strip_keeps_a_whole_number_of_scaled_frames() -> None:
    assert scaled_size((1024, 3072), 256, (1024, 1024)) == (256, 768)
    assert scaled_size((1024, 1024), 256, (1024, 512)) == (256, 256)  # two frames of 256 x 128
    assert scaled_size((890, 1024), 256, None) == (222, 256)


def test_a_lite_pack_is_scaled_without_pbr_maps_and_with_scaled_animation_metadata(tmp_path: Path) -> None:
    source = make_source(tmp_path)

    folders = build_packs(source, tmp_path / "packs", "t", (256,), keep_pbr=False, make_zip=False)

    assert folders[256].name == "t-256px-lite"
    textures = folders[256] / "assets" / "mod" / "textures" / "block"
    assert Image.open(textures / "plain.png").size == (256, 256)
    assert Image.open(textures / "water.png").size == (256, 768)
    assert Image.open(textures / "wide.png").size == (256, 256)  # still two frames, each 256 x 128
    assert not (textures / "plain_n.png").exists()
    assert json.loads((textures / "wide.png.mcmeta").read_text())["animation"] == {"width": 256, "height": 128}
    assert json.loads((textures / "water.png.mcmeta").read_text())["animation"] == {"frametime": 2}
    assert json.loads((textures / "panel.png.mcmeta").read_text())["gui"]["scaling"]["width"] == 6  # resolution independent
    assert json.loads((folders[256] / "pack.mcmeta").read_text())["pack"]["description"] == "Test pack [256px]"


def test_pbr_maps_are_kept_and_scaled_by_default_and_the_zip_has_pack_mcmeta_at_the_top(tmp_path: Path) -> None:
    source = make_source(tmp_path)

    folders = build_packs(source, tmp_path / "packs", "t", (128,))

    assert Image.open(folders[128] / "assets/mod/textures/block/plain_n.png").size == (128, 128)
    names = zipfile.ZipFile(folders[128].with_suffix(".zip")).namelist()
    assert "pack.mcmeta" in names
    assert ".qwen_resourcepack_batch.lock" not in names


def test_a_second_run_does_not_rewrite_converted_textures(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    folders = build_packs(source, tmp_path / "packs", "t", (256,), make_zip=False)
    target = folders[256] / "assets/mod/textures/block/plain.png"
    before = target.stat().st_mtime_ns

    build_packs(source, tmp_path / "packs", "t", (256,), make_zip=False)

    assert target.stat().st_mtime_ns == before


def test_a_pbr_map_keeps_its_data_in_every_channel_including_alpha(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    # Normal map with height 0 in alpha: premultiplied scaling would zero the colour channels.
    Image.new("RGBA", (1024, 1024), (128, 128, 200, 0)).save(source / "assets/mod/textures/block/plain_n.png")

    folders = build_packs(source, tmp_path / "packs", "t", (256,), make_zip=False)

    pixel = Image.open(folders[256] / "assets/mod/textures/block/plain_n.png").getpixel((10, 10))
    assert pixel == (128, 128, 200, 0)


def test_a_texture_removed_during_the_run_is_skipped_not_fatal(tmp_path: Path) -> None:
    from pack_resolutions import _convert

    missing = tmp_path / "gone.png"

    assert _convert((missing, {256: tmp_path / "out" / "gone.png"})) == 0
