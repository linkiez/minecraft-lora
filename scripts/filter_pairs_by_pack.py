#!/usr/bin/env python3
"""Keep only the training pairs whose reference texture comes from a resource pack in the target style.

`texture/` is usually several packs merged together (the style pack plus UI, icon or mod packs in other styles).
Replaying the merge order tells which pack supplied each texture, so pairs from packs in another style can be
dropped before a dataset teaches the LoRA the wrong look.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path


def texture_owners(packs_dir: Path, ordered_packs: list[str]) -> dict[str, str]:
    """Map each ``assets/...png`` path to the pack applied last (highest priority) that contains it."""
    owners: dict[str, str] = {}
    for name in ordered_packs:
        try:
            with zipfile.ZipFile(packs_dir / name) as archive:
                for info in archive.infolist():
                    parts = Path(info.filename).parts
                    if info.is_dir() or "assets" not in parts or not info.filename.lower().endswith(".png"):
                        continue
                    owners[Path(*parts[parts.index("assets"):]).as_posix()] = name
        except zipfile.BadZipFile:
            continue
    return owners


def game_pack_order(packs_dir: Path) -> list[str]:
    """Zips in the order the game applies them: disabled packs first, then ``options.txt`` order (last wins)."""
    options = (packs_dir.parent / "options.txt").read_text(encoding="utf-8")
    match = re.search(r"^resourcePacks:(.*)$", options, re.MULTILINE)
    enabled = [name[5:] for name in json.loads(match.group(1)) if name.startswith("file/")] if match else []
    zips = sorted(path.name for path in packs_dir.glob("*.zip"))
    return [name for name in zips if name not in enabled] + [name for name in enabled if name in zips]


def filter_pairs(pairs_csv: Path, output_csv: Path, owners: dict[str, str], pack_pattern: str) -> int:
    """Write the pairs whose reference texture's pack name matches ``pack_pattern``; returns how many were kept."""
    pattern = re.compile(pack_pattern, re.IGNORECASE)
    with pairs_csv.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fieldnames = list(reader.fieldnames or [])
        rows = [row for row in reader if pattern.search(owners.get(row["rel_key"], ""))]
    with output_csv.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packs-dir", type=Path, required=True, help="The game's resourcepacks folder.")
    parser.add_argument("--pairs-csv", type=Path, default=Path("datasets/lora_prep/pairs.csv"))
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--pack-pattern", default=r"bdcraft|sphax", help="Regex matched against the pack file name.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    owners = texture_owners(args.packs_dir, game_pack_order(args.packs_dir))
    kept = filter_pairs(args.pairs_csv, args.output_csv, owners, args.pack_pattern)
    print(f"Pairs kept: {kept} output={args.output_csv}", flush=True)


if __name__ == "__main__":
    main()
