import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from native_resolution import enlargement_factor, native_resolution_frames
from qwen_texture_processing import process_texture


def art(side: int = 16, seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (side, side, 3), dtype=np.uint8)).convert("RGBA")


def test_an_exact_nearest_enlargement_is_detected_with_its_factor() -> None:
    assert enlargement_factor(art().resize((64, 64), Image.Resampling.NEAREST)) == 4
    assert enlargement_factor(art(16).resize((32, 32), Image.Resampling.NEAREST)) == 2


def test_real_detail_noise_and_smooth_enlargements_are_not_enlargements() -> None:
    assert enlargement_factor(art(64)) == 1
    assert enlargement_factor(art().resize((64, 64), Image.Resampling.BICUBIC)) == 1


def test_a_flat_image_is_left_alone() -> None:
    assert enlargement_factor(Image.new("RGBA", (64, 64), (10, 20, 30, 255))) == 1


def test_animation_frames_share_one_factor() -> None:
    first = art(16, 1).resize((64, 64), Image.Resampling.NEAREST)
    second = art(16, 2).resize((32, 32), Image.Resampling.NEAREST).resize((64, 64), Image.Resampling.NEAREST)  # 4x as well
    third = art(32, 3).resize((64, 64), Image.Resampling.NEAREST)  # only 2x

    assert [frame.size for frame in native_resolution_frames([first, second])] == [(16, 16), (16, 16)]
    assert [frame.size for frame in native_resolution_frames([first, third])] == [(32, 32), (32, 32)]


def test_the_model_receives_the_native_art_not_the_enlarged_copy(tmp_path: Path) -> None:
    source = tmp_path / "mods" / "assets" / "mod" / "textures" / "spell" / "skull64.png"
    source.parent.mkdir(parents=True)
    art().resize((64, 64), Image.Resampling.NEAREST).convert("RGB").save(source)
    output_root = tmp_path / "out"
    output = output_root / "assets" / "mod" / "textures" / "spell" / "skull64.png"
    received: list[tuple[int, int]] = []

    def render(frame: Image.Image, *_args, **_kwargs) -> Image.Image:
        received.append(frame.size)
        return frame.convert("RGB").resize((128, 128))

    process_texture(source, output, output_root, None, 64, 2.0, render, overwrite=True, native_alpha=True)

    assert received == [(16, 16)]
    assert Image.open(output).size == (64, 64)  # the output size does not depend on the source size
