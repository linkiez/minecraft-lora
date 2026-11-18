#!/usr/bin/env python3
"""Upscale the control images of a training dataset with the same ComfyUI upscale model the batch uses.

The generation workflow enlarges every 16 px source with an upscale model before the model sees it. A LoRA trained on raw
16 px controls learns from a different input than it gets at generation time, so the dataset's controls are passed
through the same upscale model. Controls are replaced in place (the dataset's control files and musubi links).
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from qwen_comfy_renderer import ComfyRenderer

INPUT_SUBFOLDER = "training_controls"
# PNG text chunk written on upscaled controls, so a rerun never upscales a control twice.
UPSCALED_MARKER = "upscaled-by"
ALPHA_SCALE = 4.0  # the upscale models in use are 4x; alpha follows bilinearly, as in the generation workflow


def upscale_workflow(input_name: str, model_name: str, output_prefix: str) -> dict:
    """ComfyUI API graph: colour through the upscale model, alpha scaled bilinearly, rejoined and saved as RGBA."""
    return {
        "prompt": {
            "1": {"class_type": "LoadImage", "inputs": {"image": input_name}},
            "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model_name}},
            "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["1", 1]}},
            "5": {
                "class_type": "ImageScaleBy",
                "inputs": {"image": ["4", 0], "upscale_method": "bilinear", "scale_by": ALPHA_SCALE},
            },
            "6": {"class_type": "ImageToMask", "inputs": {"image": ["5", 0], "channel": "red"}},
            "7": {"class_type": "JoinImageWithAlpha", "inputs": {"image": ["3", 0], "alpha": ["6", 0]}},
            "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": output_prefix}},
        }
    }


def is_upscaled(path: Path) -> bool:
    """True when the control was already written by this script."""
    with Image.open(path) as image:
        return UPSCALED_MARKER in image.info


def upscale_controls(dataset_root: Path, comfy_root: Path, api_url: str, model_name: str) -> int:
    """Replace every control listed in the dataset's metadata with its upscaled version; returns the count."""
    client = ComfyRenderer(api_url, comfy_root, {"prompt": {}}, steps=1, lora_strength=0.0, category_loras={})
    input_root = comfy_root / "input" / INPUT_SUBFOLDER
    input_root.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (dataset_root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    done = 0
    for record in records:
        control_path = Path(record["control_path"])
        if is_upscaled(control_path):
            continue
        with Image.open(control_path) as control:
            staged_name = f"{uuid.uuid4().hex}.png"
            control.convert("RGBA").save(input_root / staged_name)
        try:
            prefix = f"{INPUT_SUBFOLDER}/{staged_name[:-4]}"
            submitted = client.request_json("/prompt", upscale_workflow(f"{INPUT_SUBFOLDER}/{staged_name}", model_name, prefix))
            info = client.wait_for_history(submitted["prompt_id"])["outputs"]["8"]["images"][0]
            produced = comfy_root / "output" / info.get("subfolder", "") / info["filename"]
            marker = PngInfo()
            marker.add_text(UPSCALED_MARKER, model_name)
            with Image.open(produced) as upscaled:
                # Opaque controls stay RGB; rewriting in place updates the musubi link target too.
                image = upscaled.convert("RGBA")
                if image.getchannel("A").getextrema()[0] == 255:
                    image = image.convert("RGB")
                image.save(control_path, pnginfo=marker)
            produced.unlink(missing_ok=True)
        finally:
            (input_root / staged_name).unlink(missing_ok=True)
        done += 1
    return done


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--comfy-root", type=Path, default=Path("tools/ComfyUI"))
    parser.add_argument("--api-url", default="http://127.0.0.1:8189")
    parser.add_argument("--upscale-model", default="4xNomos8kDAT.pth")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    count = upscale_controls(args.dataset_root.resolve(), args.comfy_root.resolve(), args.api_url, args.upscale_model)
    print(f"Controls upscaled: {count}", flush=True)


if __name__ == "__main__":
    main()
