#!/usr/bin/env python3
"""Compare Qwen-Image-2.1 prompt variants for one texture category on textures the reference pack already has.

Every variant runs the real processing pipeline (cutout, entity and block paths included) on the same sampled
textures with the same seeds. The script writes the outputs, a contact sheet (source, reference, one column per
variant) and the CLIP similarity of every output to the reference texture. CLIP only flags gross drift; pick the
variant on the contact sheet.

The variants file is JSON: ``{"variant name": "prompt body with {name}", ...}``; ``"current"`` (the body in use) is
always added.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image

from evaluate_qwen21_loras import contact_sheet
from filter_pairs_by_similarity import clip_similarity, clip_view
from qwen21_renderer import Qwen21Renderer
from qwen_texture_processing import process_texture, selection_category
from resourcepack_layout import discover_textures
from prepare_qwen_edit_training_dataset import load_frames

CURRENT = "current"


def sample_textures(
    discovered: dict[Path, Path],
    category: str,
    reference_root: Path | None,
    count: int,
    seed: int,
    match: str | None = None,
) -> list[Path]:
    """``count`` textures of ``category``, picked reproducibly from ``seed``.

    With a ``reference_root`` only textures the reference pack has are candidates; ``match`` keeps only paths that
    contain it (a family such as ``enchanted_book``).
    """
    candidates = sorted(
        path
        for path in discovered
        if selection_category(path) == category
        and (reference_root is None or (reference_root / path).is_file())
        and (match is None or match in path.as_posix())
    )
    return sorted(random.Random(seed).sample(candidates, min(count, len(candidates))))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--category", required=True, help="item, block, particle, environment, entity or texture")
    parser.add_argument("--variants", type=Path, required=True, help="JSON file: variant name -> prompt body")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source-root", type=Path, default=Path("."))
    parser.add_argument("--reference-root", type=Path, default=Path("texture"))
    parser.add_argument("--match", help="Only sample paths containing this text (e.g. enchanted_book)")
    parser.add_argument("--body", help="Prompt body key the variants replace (default: the category's own)")
    parser.add_argument(
        "--any-texture",
        action="store_true",
        help="Also sample textures the reference pack lacks (no reference column, no CLIP scores)",
    )
    parser.add_argument("--workflow", type=Path, default=Path("configs/qwen_image_2_1_edit.json"))
    parser.add_argument("--comfy-root", type=Path, default=Path("tools/ComfyUI"))
    parser.add_argument("--api-url", default="http://127.0.0.1:8189")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--clip-model", default="openai/clip-vit-large-patch14")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    discovered = discover_textures(args.source_root.resolve())
    reference_root = None if args.any_texture else args.reference_root
    picked = sample_textures(discovered, args.category, reference_root, args.samples, args.seed, args.match)
    variants: dict[str, str | None] = {CURRENT: None, **json.loads(args.variants.read_text(encoding="utf-8"))}
    template = json.loads(args.workflow.read_text(encoding="utf-8"))
    outputs: dict[str, list[Image.Image]] = {}
    for label, body in variants.items():
        # The body key the renderer reads: entities (and generic UV atlases) use the atlas body.
        key = args.body or ("atlas" if args.category == "entity" else args.category)
        renderer = Qwen21Renderer(
            args.api_url, args.comfy_root, template, prompt_bodies=None if body is None else {key: body}
        )
        renderer.wait_until_ready()
        pack = args.output / label
        for relative in picked:
            process_texture(
                discovered[relative], pack / relative, pack, None, args.resolution, 2.0, renderer, True, True
            )
        outputs[label] = [load_frames(pack / relative)[0] for relative in picked]
        print(f"Rendered {label}", flush=True)
    sources = [load_frames(discovered[relative])[0] for relative in picked]
    if reference_root is None:
        rows = [[sources[i], *(images[i] for images in outputs.values())] for i in range(len(picked))]
        contact_sheet(["source", *outputs], rows).convert("RGB").save(args.output / "contact_sheet.jpg", quality=90)
        return
    references = [load_frames(reference_root / relative)[0] for relative in picked]
    similarity = clip_similarity(args.clip_model)
    reference_views = [clip_view(reference, pixel_art=False) for reference in references]
    scores = {
        label: similarity([clip_view(image, pixel_art=False) for image in images], reference_views)
        for label, images in outputs.items()
    }
    with (args.output / "scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["texture", *scores])
        for index, relative in enumerate(picked):
            writer.writerow([relative.as_posix(), *(f"{values[index]:.3f}" for values in scores.values())])
    rows = [[sources[i], references[i], *(images[i] for images in outputs.values())] for i in range(len(picked))]
    contact_sheet(["source", "reference", *outputs], rows).convert("RGB").save(
        args.output / "contact_sheet.jpg", quality=90
    )
    for label, values in scores.items():
        print(f"{label}: mean CLIP similarity to reference {sum(values) / max(1, len(values)):.3f}")


if __name__ == "__main__":
    main()
