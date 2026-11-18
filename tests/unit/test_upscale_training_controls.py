import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from upscale_training_controls import upscale_workflow


def test_upscale_workflow_loads_upscales_and_saves_the_control() -> None:
    workflow = upscale_workflow("training_controls/gem.png", "4xNomos8kDAT.pth", "training_controls/out_gem")

    nodes = workflow["prompt"]
    assert nodes["1"]["inputs"]["image"] == "training_controls/gem.png"
    assert nodes["2"]["inputs"]["model_name"] == "4xNomos8kDAT.pth"
    assert nodes["3"]["inputs"] == {"upscale_model": ["2", 0], "image": ["1", 0]}
    assert nodes["4"]["inputs"] == {"images": ["3", 0], "filename_prefix": "training_controls/out_gem"}
