#!/usr/bin/env python3
"""Build smaller, lighter copies of the generated resource pack, one per resolution, ready for the game.

The generated pack (1024 px, with LabPBR maps) is far too heavy to load: tens of gigabytes of PNG, animations stored as
strips up to 1024 x 49152 px, and a block atlas that no GPU can stitch. Each copy made here

* is scaled by ``resolution / 1024`` (every texture keeps its aspect ratio; animation strips keep whole frames and the
  frame size in their ``.mcmeta`` is scaled with them; nine-slice and other metadata are resolution independent),
* keeps the ``_n`` / ``_s`` LabPBR maps scaled like their textures, so shader packs keep working (``--no-pbr`` leaves
  them out for the lightest pack, written to ``<name>-<resolution>px-lite``),
* is written with optimised PNG encoding, and
* is zipped next to the folder (PNGs stored, since they are already compressed).

    scripts/pack_resolutions.py                                  # 512, 256, 128 and 64 px in output/packs/
    scripts/pack_resolutions.py --resolutions 256 --no-pbr       # no shader maps
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

NATIVE_RESOLUTION = 1024
PBR_SUFFIXES = ("_n.png", "_s.png")
IGNORED_FILES = {".qwen_resourcepack_batch.lock"}
DEFAULT_RESOLUTIONS = (512, 256, 128, 64)
PACK_METADATA = "pack.mcmeta"
PACK_ICON = "pack.png"


def scaled_frame(frame: tuple[int, int], resolution: int) -> tuple[int, int]:
    """Frame size after scaling the pack from the native resolution to ``resolution`` (at least 1 px)."""
    ratio = resolution / NATIVE_RESOLUTION
    return max(1, round(frame[0] * ratio)), max(1, round(frame[1] * ratio))


def animation_frame(metadata: dict, texture_width: int) -> tuple[int, int] | None:
    """Frame size in pixels of an animated texture, or None when ``metadata`` does not animate it.

    Without an explicit size the frames are squares as wide as the texture, as in the game.
    """
    animation = metadata.get("animation")
    if not isinstance(animation, dict):
        return None
    width, height = animation.get("width"), animation.get("height")
    if width is None and height is None:
        return texture_width, texture_width
    return int(width or height), int(height or width)


def scaled_size(size: tuple[int, int], resolution: int, frame: tuple[int, int] | None) -> tuple[int, int]:
    """Texture size at ``resolution``; an animation strip keeps a whole number of (scaled) frames."""
    if frame is None:
        return scaled_frame(size, resolution)
    new_width, new_height = scaled_frame(frame, resolution)
    return max(1, size[0] // frame[0]) * new_width, max(1, size[1] // frame[1]) * new_height


def scaled_metadata(metadata: dict, resolution: int, frame: tuple[int, int] | None) -> dict:
    """``metadata`` with the animation frame size (pixels) scaled; every other key is resolution independent."""
    animation = metadata.get("animation")
    if frame is None or not isinstance(animation, dict):
        return metadata
    if "width" in animation or "height" in animation:
        new_width, new_height = scaled_frame(frame, resolution)
        animation = {**animation, "width": new_width, "height": new_height}
    return {**metadata, "animation": animation}


def _read_metadata(texture: Path) -> dict:
    path = Path(f"{texture}.mcmeta")
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _write_atomic(target: Path, write) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp")
    write(temporary)
    os.replace(temporary, target)


def resize(image: Image.Image, size: tuple[int, int], data_map: bool) -> Image.Image:
    """``image`` scaled to ``size``.

    A colour texture is scaled with Lanczos (Pillow premultiplies RGBA, so transparent borders do not bleed dark
    fringes). A LabPBR map holds data in every channel, alpha included (height in the normal map, emission in the
    specular map): each channel is scaled on its own, without premultiplying, and with a box filter that cannot overshoot.
    """
    if size == image.size:
        return image
    if not data_map:
        return image.resize(size, Image.Resampling.LANCZOS)
    return Image.merge(image.mode, [band.resize(size, Image.Resampling.BOX) for band in image.split()])


def convert_texture(source: Path, targets: dict[int, Path]) -> int:
    """Write ``source`` scaled to every resolution of ``targets`` (resolution -> output path); returns files written."""
    metadata = _read_metadata(source)
    written = 0
    image: Image.Image | None = None
    for resolution, target in targets.items():
        if target.is_file() and target.stat().st_mtime >= source.stat().st_mtime:
            continue  # already converted: lets an interrupted run resume
        if image is None:
            image = Image.open(source)
            image = image.convert("RGBA") if image.mode == "P" else image
        frame = animation_frame(metadata, image.width)
        size = scaled_size(image.size, resolution, frame)
        resized = resize(image, size, source.name.endswith(PBR_SUFFIXES))
        _write_atomic(target, lambda path, resized=resized: resized.save(path, format="PNG", optimize=True))
        if metadata:
            text = json.dumps(scaled_metadata(metadata, resolution, frame), indent=4)
            Path(f"{target}.mcmeta").write_text(text + "\n", encoding="utf-8")
        written += 1
    return written


def _convert(job: tuple[Path, dict[int, Path]]) -> int:
    try:
        return convert_texture(*job)
    except FileNotFoundError:
        return 0  # the generator or the review UI removed the texture after the file list was taken


def pack_files(source: Path, keep_pbr: bool) -> list[Path]:
    """Textures of the pack as paths relative to ``source`` (PBR maps only when ``keep_pbr``)."""
    found = []
    for path in sorted(source.rglob("*.png")):
        relative = path.relative_to(source)
        if relative.as_posix() == PACK_ICON or path.name in IGNORED_FILES or path.name.startswith("."):
            continue
        if not keep_pbr and path.name.endswith(PBR_SUFFIXES):
            continue
        found.append(relative)
    return found


def write_pack_metadata(source: Path, folder: Path, resolution: int) -> None:
    """``pack.mcmeta`` with the resolution in the description, and the pack icon, copied into ``folder``."""
    metadata = json.loads((source / PACK_METADATA).read_text(encoding="utf-8"))
    pack = metadata.setdefault("pack", {})
    pack["description"] = f"{pack.get('description', '')} [{resolution}px]".strip()
    folder.mkdir(parents=True, exist_ok=True)
    (folder / PACK_METADATA).write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if (source / PACK_ICON).is_file():
        shutil.copy2(source / PACK_ICON, folder / PACK_ICON)


def zip_pack(folder: Path, archive: Path) -> None:
    """Zip the contents of ``folder`` with ``pack.mcmeta`` at the top level (PNGs stored: they do not compress)."""
    temporary = archive.with_name(f".{archive.name}.tmp")
    with zipfile.ZipFile(temporary, "w") as zipped:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            method = zipfile.ZIP_STORED if path.suffix == ".png" else zipfile.ZIP_DEFLATED
            zipped.write(path, path.relative_to(folder).as_posix(), compress_type=method)
    os.replace(temporary, archive)


def build_packs(
    source: Path,
    output_root: Path,
    name: str,
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS,
    keep_pbr: bool = True,
    make_zip: bool = True,
    workers: int = 1,
) -> dict[int, Path]:
    """Build one pack per resolution under ``output_root``; returns resolution -> pack folder."""
    suffix = "" if keep_pbr else "-lite"  # a pack without the shader maps never shares a folder with one that has them
    folders = {resolution: output_root / f"{name}-{resolution}px{suffix}" for resolution in resolutions}
    for resolution, folder in folders.items():
        write_pack_metadata(source, folder, resolution)
    jobs = [
        (source / relative, {resolution: folder / relative for resolution, folder in folders.items()})
        for relative in pack_files(source, keep_pbr)
    ]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            for done, _ in enumerate(pool.map(_convert, jobs, chunksize=16), 1):
                if done % 500 == 0:
                    print(f"{done}/{len(jobs)} textures", flush=True)
    else:
        for job in jobs:
            _convert(job)
    if make_zip:
        for folder in folders.values():
            zip_pack(folder, folder.with_suffix(".zip"))
    return folders


def _size(path: Path) -> str:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.is_dir() else path.stat().st_size
    return f"{total / 2**20:,.0f} MiB"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=Path("output/resourcepack_1024x_pbr"))
    parser.add_argument("--output-root", type=Path, default=Path("output/packs"))
    parser.add_argument("--name", default="qwen21", help="pack folder prefix: <name>-<resolution>px")
    parser.add_argument("--resolutions", type=int, nargs="+", default=list(DEFAULT_RESOLUTIONS))
    parser.add_argument("--no-pbr", dest="keep_pbr", action="store_false", help="leave out the _n/_s shader maps")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    folders = build_packs(
        args.source.resolve(), args.output_root.resolve(), args.name, tuple(args.resolutions),
        args.keep_pbr, not args.no_zip, args.workers,
    )
    for resolution, folder in folders.items():
        archive = folder.with_suffix(".zip")
        print(f"{resolution:>5} px  {_size(folder):>10}  {folder}" + (f"  (zip {_size(archive)})" if archive.is_file() else ""))


if __name__ == "__main__":
    main()
