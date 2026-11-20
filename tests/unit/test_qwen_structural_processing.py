from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_structural_processing import load_source_image
from qwen_texture_processing import process_texture


def test_process_texture_upscales_entity_with_crisp_uv_alpha(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source_image = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    source_image.paste(Image.new("RGBA", (3, 2), (180, 90, 40, 255)), (1, 1))
    source_image.save(source)
    output_root = tmp_path / "pack"
    output = output_root / "assets/mod/textures/entity/citizen.png"
    render_calls = 0

    def render(_: Image.Image, __: str, ___: str) -> Image.Image:
        nonlocal render_calls
        render_calls += 1
        return Image.new("RGBA", (64, 64), (70, 160, 220, 255))

    assert process_texture(
        source,
        output,
        output_root,
        tmp_path / "references",
        resolution=32,
        normal_strength=2.0,
        render_frame=render,
        overwrite=False,
    )
    with Image.open(output) as generated:
        expected_alpha = source_image.getchannel("A").resize(generated.size, Image.Resampling.NEAREST)
        assert generated.getchannel("A").tobytes() == expected_alpha.tobytes()  # rectangular islands stay exact
    assert render_calls == 0
    assert output.with_name("citizen_n.png").is_file()
    assert output.with_name("citizen_s.png").is_file()


def test_process_texture_upscales_gui_with_crisp_alpha_and_no_pbr(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    source_image = Image.new("RGBA", (8, 4), (0, 0, 0, 0))
    source_image.paste(Image.new("RGBA", (3, 2), (210, 40, 70, 255)), (1, 1))
    source_image.save(source)
    Path(f"{source}.mcmeta").write_text('{"gui": {"scaling": {"type": "stretch"}}}')
    output_root = tmp_path / "pack"
    output = output_root / "assets/mod/textures/gui/widgets.png"
    render_calls = 0

    def render(_: Image.Image, __: str, ___: str) -> Image.Image:
        nonlocal render_calls
        render_calls += 1
        return Image.new("RGB", (1024, 1024), (60, 180, 230))

    assert process_texture(
        source,
        output,
        output_root,
        tmp_path / "references",
        resolution=128,
        normal_strength=2.0,
        render_frame=render,
        overwrite=False,
    )
    assert render_calls == 0
    with Image.open(output) as generated:
        assert generated.size == (128, 64)
        assert generated.mode == "RGBA"
        expected_alpha = source_image.getchannel("A").resize(generated.size, Image.Resampling.NEAREST)
        assert generated.getchannel("A").tobytes() == expected_alpha.tobytes()
    assert output.read_bytes() != source.read_bytes()
    assert Path(f"{output}.mcmeta").read_bytes() == Path(f"{source}.mcmeta").read_bytes()
    assert not output.with_name("widgets_n.png").exists()
    assert not output.with_name("widgets_s.png").exists()

    assert not process_texture(
        source,
        output,
        output_root,
        tmp_path / "references",
        resolution=128,
        normal_strength=2.0,
        render_frame=render,
        overwrite=False,
    )
    assert render_calls == 0


def test_process_texture_copies_malformed_gui_without_rendering(tmp_path: Path) -> None:
    source = tmp_path / "broken.png"
    source.write_bytes(b"\x89PNG\r\n\x1a\nmalformed")
    output_root = tmp_path / "pack"
    output = output_root / "assets/mod/textures/gui/broken.png"
    render_calls = 0

    def render(_: Image.Image, __: str, ___: str) -> Image.Image:
        nonlocal render_calls
        render_calls += 1
        return Image.new("RGB", (16, 16), (255, 255, 255))

    assert process_texture(
        source,
        output,
        output_root,
        tmp_path / "references",
        resolution=4096,
        normal_strength=2.0,
        render_frame=render,
        overwrite=False,
    )
    assert render_calls == 0
    assert output.read_bytes() == source.read_bytes()

    assert not process_texture(
        source,
        output,
        output_root,
        tmp_path / "references",
        resolution=4096,
        normal_strength=2.0,
        render_frame=render,
        overwrite=False,
    )
    assert render_calls == 0


def test_load_source_image_expands_palette_transparency_to_alpha(tmp_path: Path) -> None:
    path = tmp_path / "palette.png"
    palette = Image.new("P", (4, 4), 0)
    palette.putpalette([255, 0, 0, 0, 255, 0] + [0] * 250 * 3)
    palette.putpixel((1, 1), 1)
    palette.save(path, transparency=0)

    loaded = load_source_image(path)

    assert loaded.mode == "RGBA"
    assert loaded.getpixel((0, 0))[3] == 0
    assert loaded.getpixel((1, 1)) == (0, 255, 0, 255)


def test_mod_screens_are_gui_textures() -> None:
    from qwen_structural_processing import is_gui_texture

    assert is_gui_texture(Path("assets/odyssey/textures/screens/sorcerer_gui_box.png"))
    assert not is_gui_texture(Path("assets/odyssey/textures/item/screen.png"))
