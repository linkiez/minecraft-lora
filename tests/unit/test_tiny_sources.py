import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from qwen_texture_processing import process_texture


def fail_if_called(*_args, **_kwargs):
    raise AssertionError("the model must not redraw a source this small")


def test_a_tiny_particle_is_enlarged_without_asking_the_model(tmp_path: Path) -> None:
    source = tmp_path / "mods" / "assets" / "mod" / "textures" / "particle" / "leaf_0.png"
    source.parent.mkdir(parents=True)
    leaf = Image.new("RGBA", (3, 3), (0, 0, 0, 0))
    leaf.putpixel((1, 1), (120, 130, 220, 255))
    leaf.putpixel((0, 1), (120, 130, 220, 255))
    leaf.save(source)
    output_root = tmp_path / "out"
    output = output_root / "assets" / "mod" / "textures" / "particle" / "leaf_0.png"

    process_texture(source, output, output_root, None, 64, 2.0, fail_if_called, overwrite=True, native_alpha=True)

    result = Image.open(output).convert("RGBA")
    assert result.size == (64, 64)
    assert result.getpixel((32, 32))[:3] == (120, 130, 220)  # the colour is the source's, not an invented scene
    assert result.getpixel((1, 1))[3] == 0  # and the transparent corner stays transparent
