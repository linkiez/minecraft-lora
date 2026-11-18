#!/usr/bin/env python3
"""Compare Qwen-Image-2.1 style LoRA checkpoints against the zero-shot model on held-out texture pairs.

Every variant renders the first frame of each held-out plain texture through the generation workflow with the same
seed. The script writes the raw drawings, a contact sheet (source, reference, one column per variant) and the CLIP
similarity of every drawing to the reference texture. A checkpoint is only worth shipping when it beats zero-shot.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from filter_pairs_by_similarity import clip_similarity, clip_view
from prepare_qwen_edit_training_dataset import load_frames
from qwen21_renderer import Qwen21Renderer, with_style_lora

CELL = 256
HEADER = 24
CHECKER = ((150, 150, 150, 255), (200, 200, 200, 255))
ZERO_SHOT = "none"


def variant_label(lora: str, strength: float) -> str:
    """Short column name: ``zero-shot`` or the checkpoint step with its strength."""
    if lora == ZERO_SHOT:
        return "zero-shot"
    step = re.search(r"step\d+", lora)
    return f"{step.group(0) if step else Path(lora).stem}@{strength:g}"


def _cell(image: Image.Image) -> Image.Image:
    rgba = image.convert("RGBA")
    pixel_art = rgba.width < CELL
    rgba = rgba.resize((CELL, CELL), Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS)
    background = Image.new("RGBA", (CELL, CELL), CHECKER[0])
    square = CELL // 8
    draw = ImageDraw.Draw(background)
    for y in range(0, CELL, square):
        for x in range(0, CELL, square):
            if (x // square + y // square) % 2:
                draw.rectangle((x, y, x + square - 1, y + square - 1), fill=CHECKER[1])
    return Image.alpha_composite(background, rgba)


def contact_sheet(labels: list[str], rows: list[list[Image.Image]]) -> Image.Image:
    """Grid of ``rows`` (one image per label) on a transparency checkerboard, with the labels on top."""
    sheet = Image.new("RGBA", (len(labels) * CELL, HEADER + len(rows) * CELL), (30, 30, 30, 255))
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(labels):
        draw.text((column * CELL + 6, 6), label, fill=(255, 255, 255, 255))
    for row_index, row in enumerate(rows):
        for column, image in enumerate(row):
            sheet.paste(_cell(image), (column * CELL, HEADER + row_index * CELL))
    return sheet


def _install_lora(lora: Path, comfy_root: Path) -> str:
    """Link a checkpoint into ComfyUI's LoRA folder and return the name the workflow refers to."""
    link = comfy_root / "models" / "loras" / lora.name
    if not link.exists():
        link.symlink_to(lora.resolve())
    return lora.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", type=Path, required=True, help="holdout.csv written by the dataset builder.")
    parser.add_argument("--lora", type=Path, action="append", default=[], help="ComfyUI-format checkpoint.")
    parser.add_argument("--strength", type=float, action="append", help="Style LoRA strengths (default: 1.0).")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workflow", type=Path, default=Path("configs/qwen_image_2_1_edit.json"))
    parser.add_argument("--comfy-root", type=Path, default=Path("tools/ComfyUI"))
    parser.add_argument("--api-url", default="http://127.0.0.1:8189")
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.holdout.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    template = json.loads(args.workflow.read_text(encoding="utf-8"))
    strengths = args.strength or [1.0]
    variants = [(ZERO_SHOT, 1.0)] + [
        (_install_lora(lora, args.comfy_root), strength) for lora in args.lora for strength in strengths
    ]
    sources = [load_frames(Path(row["base_path"]))[0] for row in rows]
    references = [load_frames(Path(row["resource_path"]))[0] for row in rows]
    drawings: dict[str, list[Image.Image]] = {}
    for lora, strength in variants:
        label = variant_label(lora, strength)
        workflow = template if lora == ZERO_SHOT else with_style_lora(template, lora, strength)
        renderer = Qwen21Renderer(args.api_url, args.comfy_root, workflow)
        renderer.wait_until_ready()
        drawings[label] = []
        for row, source in zip(rows, sources, strict=True):
            drawing = renderer(source, "", row["rel_key"], seed_key=row["rel_key"])
            path = args.output / label / row["rel_key"]
            path.parent.mkdir(parents=True, exist_ok=True)
            drawing.save(path)
            drawings[label].append(drawing)
        print(f"Rendered {label}", flush=True)

    similarity = clip_similarity(args.clip_model)
    reference_views = [clip_view(reference, pixel_art=False) for reference in references]
    scores = {
        label: similarity([clip_view(d, pixel_art=False) for d in images], reference_views)
        for label, images in drawings.items()
    }
    with (args.output / "scores.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["rel_key", *scores])
        for index, row in enumerate(rows):
            writer.writerow([row["rel_key"], *(f"{values[index]:.3f}" for values in scores.values())])
    labels = ["source", "reference", *drawings]
    grid = [[sources[i], references[i], *(images[i] for images in drawings.values())] for i in range(len(rows))]
    contact_sheet(labels, grid).convert("RGB").save(args.output / "contact_sheet.jpg", quality=90)
    for label, values in scores.items():
        print(f"{label}: mean CLIP similarity to reference {sum(values) / len(values):.3f}")


if __name__ == "__main__":
    main()
