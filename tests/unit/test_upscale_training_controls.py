import sys
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from upscale_training_controls import UPSCALED_MARKER, is_upscaled, upscale_workflow


def test_upscale_workflow_upscales_colour_with_the_model_and_alpha_bilinearly() -> None:
    workflow = upscale_workflow("training_controls/gem.png", "4xNomos8kDAT.pth", "training_controls/out_gem")

    nodes = workflow["prompt"]
    assert nodes["1"]["inputs"]["image"] == "training_controls/gem.png"
    assert nodes["2"]["inputs"]["model_name"] == "4xNomos8kDAT.pth"
    assert nodes["3"]["inputs"] == {"upscale_model": ["2", 0], "image": ["1", 0]}
    assert nodes["5"]["inputs"]["scale_by"] == 4.0 and nodes["5"]["inputs"]["upscale_method"] == "bilinear"
    assert nodes["7"]["inputs"] == {"image": ["3", 0], "alpha": ["6", 0]}
    assert nodes["8"]["inputs"] == {"images": ["7", 0], "filename_prefix": "training_controls/out_gem"}


def test_upscaled_controls_are_recognised_by_their_marker(tmp_path: Path) -> None:
    plain = tmp_path / "plain.png"
    marked = tmp_path / "marked.png"
    Image.new("RGBA", (64, 64)).save(plain)
    info = PngInfo()
    info.add_text(UPSCALED_MARKER, "4xNomos8kDAT.pth")
    Image.new("RGBA", (64, 64)).save(marked, pnginfo=info)

    assert not is_upscaled(plain) and is_upscaled(marked)
