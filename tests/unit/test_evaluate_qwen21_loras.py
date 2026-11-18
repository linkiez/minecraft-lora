import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from evaluate_qwen21_loras import CELL, HEADER, contact_sheet, variant_label


def test_variant_label_names_zero_shot_and_checkpoints() -> None:
    assert variant_label("none", 1.0) == "zero-shot"
    assert variant_label("minecraft-item-step00000400_comfyui.safetensors", 0.8) == "step00000400@0.8"


def test_contact_sheet_has_one_cell_per_image_below_a_header() -> None:
    small = Image.new("RGBA", (16, 16), (255, 0, 0, 255))
    large = Image.new("RGBA", (1024, 1024), (0, 0, 255, 128))

    sheet = contact_sheet(["source", "reference", "zero-shot"], [[small, large, large], [small, large, large]])

    assert sheet.size == (3 * CELL, HEADER + 2 * CELL)
    assert sheet.getpixel((CELL // 2, HEADER + CELL // 2))[:3] == (255, 0, 0)
