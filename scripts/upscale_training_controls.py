#!/usr/bin/env python3
"""Upscale the control images of a training dataset with the same ComfyUI upscale model the batch uses.

`run_batch.sh` enlarges 16 px item icons with an upscale model before the model sees them. A LoRA trained on raw
16 px controls learns from a different input than it gets at generation time, so the dataset's controls are passed
through the same upscale model. Controls are replaced in place (the dataset's control files and musubi links).
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from PIL import Image

from qwen_comfy_renderer import ComfyRenderer

INPUT_SUBFOLDER = "training_controls"


def upscale_workflow(input_name: str, model_name: str, output_prefix: str) -> dict:
    """ComfyUI API graph: load the control, run the upscale model, save the result."""
    return {
        "prompt": {
            "1": {"class_type": "LoadImage", "inputs": {"image": input_name}},
            "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model_name}},
            "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": output_prefix}},
        }
    }


def upscale_controls(dataset_root: Path, comfy_root: Path, api_url: str, model_name: str) -> int:
    """Replace every control listed in the dataset's metadata with its upscaled version; returns the count."""
    client = ComfyRenderer(api_url, comfy_root, {"prompt": {}}, steps=1, lora_strength=0.0, category_loras={})
    input_root = comfy_root / "input" / INPUT_SUBFOLDER
    input_root.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in (dataset_root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
    done = 0
    for record in records:
        control_path = Path(record["control_path"])
        with Image.open(control_path) as control:
            if max(control.size) > 64:  # already upscaled by an earlier run
                continue
            staged_name = f"{uuid.uuid4().hex}.png"
            control.convert("RGB").save(input_root / staged_name)
        try:
            prefix = f"{INPUT_SUBFOLDER}/{staged_name[:-4]}"
            submitted = client.request_json("/prompt", upscale_workflow(f"{INPUT_SUBFOLDER}/{staged_name}", model_name, prefix))
            info = client.wait_for_history(submitted["prompt_id"])["outputs"]["4"]["images"][0]
            produced = comfy_root / "output" / info.get("subfolder", "") / info["filename"]
            with Image.open(produced) as upscaled:
                upscaled.convert("RGB").save(control_path)  # rewrites the musubi link target in place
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
