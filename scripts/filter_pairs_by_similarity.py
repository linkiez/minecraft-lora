#!/usr/bin/env python3
"""Drop training pairs whose reference texture shows a different object than the plain texture.

Resource packs sometimes ship a texture under a name the mod has since reused for something else (a calendar
replaced by a scroll, a flag by a banner). Such pairs teach the LoRA to invent objects. The plain and reference
textures are compared with CLIP image embeddings; pairs below the category's similarity threshold are dropped.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from prepare_qwen_edit_training_dataset import category_for, load_frames

BATCH_SIZE = 64
CLIP_INPUT_SIZE = 224
NEUTRAL_BACKGROUND = (128, 128, 128, 255)


def parse_thresholds(values: list[str], default: float) -> Callable[[str], float]:
    """``CATEGORY=VALUE`` entries; categories not listed use ``default``."""
    table = {category: float(value) for category, value in (entry.split("=", 1) for entry in values)}
    return lambda category: table.get(category, default)


def keep_pair(category: str, similarity: float, thresholds: Callable[[str], float]) -> bool:
    """True when the pair is similar enough for its category."""
    return similarity >= thresholds(category)


def clip_view(frame: Image.Image, pixel_art: bool) -> Image.Image:
    """The frame at CLIP's input width on a neutral grey background (nearest-neighbour for pixel art)."""
    rgba = frame.convert("RGBA")
    height = max(1, round(CLIP_INPUT_SIZE * rgba.height / rgba.width))
    resample = Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
    rgba = rgba.resize((CLIP_INPUT_SIZE, height), resample)
    return Image.alpha_composite(Image.new("RGBA", rgba.size, NEUTRAL_BACKGROUND), rgba).convert("RGB")


def clip_similarity(model_id: str) -> Callable[[list[Image.Image], list[Image.Image]], list[float]]:
    """A function giving the cosine similarity of the CLIP image embeddings of two equal-length image lists."""
    import torch
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPVisionModelWithProjection.from_pretrained(model_id).to(device).eval()
    processor = CLIPImageProcessor.from_pretrained(model_id)

    def embed(images: list[Image.Image]) -> torch.Tensor:
        pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            return torch.nn.functional.normalize(model(pixel_values=pixels).image_embeds, dim=-1)

    def similarity(first: list[Image.Image], second: list[Image.Image]) -> list[float]:
        return [float(value) for value in (embed(first) * embed(second)).sum(-1).tolist()]

    return similarity


def score_pairs(rows: list[dict[str, str]], model_id: str) -> list[float]:
    """Cosine similarity of the CLIP embeddings of each pair's first frames (-1 when a file cannot be read)."""
    similarity = clip_similarity(model_id)
    scores = [-1.0] * len(rows)
    pending: list[tuple[int, Image.Image, Image.Image]] = []

    def flush() -> None:
        if pending:
            values = similarity([p[1] for p in pending], [p[2] for p in pending])
            for (index, _, _), value in zip(pending, values, strict=True):
                scores[index] = value
            pending.clear()

    for index, row in enumerate(rows):
        try:
            control = load_frames(Path(row["base_path"]))[0]
            target = load_frames(Path(row["resource_path"]))[0]
        except (OSError, ValueError):
            continue
        pending.append((index, clip_view(control, pixel_art=True), clip_view(target, pixel_art=False)))
        if len(pending) == BATCH_SIZE:
            flush()
    flush()
    return scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-csv", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--model", default="openai/clip-vit-large-patch14")
    parser.add_argument("--default-threshold", type=float, default=0.6)
    parser.add_argument(
        "--threshold", action="append", default=[], metavar="CATEGORY=VALUE", help="Per-category minimum similarity."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with args.pairs_csv.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = [*(reader.fieldnames or []), "clip_similarity"]
        rows = list(reader)
    thresholds = parse_thresholds(args.threshold, args.default_threshold)
    scores = score_pairs(rows, args.model)
    kept = [
        {**row, "clip_similarity": f"{score:.3f}"}
        for row, score in zip(rows, scores, strict=True)
        if keep_pair(category_for(Path(row["rel_key"])), score, thresholds)
    ]
    with args.output_csv.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(kept)
    print(f"Pairs kept: {len(kept)} of {len(rows)} output={args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
