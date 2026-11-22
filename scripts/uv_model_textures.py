#!/usr/bin/env python3
"""Find the textures of the mods that are UV sheets of a 3D model, not icons, and keep them out of the icon pipeline.

A texture in an ``item`` folder is usually a flat sprite, but many mods ship the skin of a 3D item model there (a hammer,
an umbrella, a lute, a pistol): scattered islands that the model's faces point into. Drawn as an icon, the model paints
a whole object over the islands. The shape of the image cannot tell the two apart (the islands are irregular), the
model that uses the texture can:

* a Minecraft model with ``elements`` (directly or through its parents) maps its ``textures`` through UV islands;
* a companion layer of such a texture (``<name>_e``, ``_glow``, ``_overlay``, ``_emissive``) of the same size shares
  that layout;
* a GeckoLib model (``geo/<name>.geo.json``) has its texture chosen in code, so it is matched by name and size: an item
  texture of the mod whose name contains the model's name and has the geometry's ``texture_width`` x ``texture_height``.

The result is a manifest (``mods/uv_model_textures.json``) that ``atlas_rendering`` reads to render those textures as
atlases.

    scripts/uv_model_textures.py --jars-dir <instance>/mods
"""

from __future__ import annotations

import argparse
import json
import struct
import zipfile
from functools import lru_cache
from pathlib import Path

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "mods" / "uv_model_textures.json"
COMPANION_SUFFIXES = ("_e", "_glow", "_overlay", "_emissive")
# A companion layer is only believed on a texture large enough to be a skin; 16 px icons come in many layered variants.
MIN_COMPANION_SIDE = 32
MAX_PARENT_DEPTH = 8
PNG_HEADER_BYTES = 24


def _qualified(reference: str, namespace: str) -> str:
    return reference if ":" in reference else f"{namespace}:{reference}"


def _texture_path(reference: str, namespace: str) -> str:
    owner, path = _qualified(reference, namespace).split(":", 1)
    return f"assets/{owner}/textures/{path}.png"


def png_size(header: bytes) -> tuple[int, int] | None:
    """Width and height from the first bytes of a PNG file (None when it is not one)."""
    if len(header) < PNG_HEADER_BYTES or header[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", header[16:24])


def _has_elements(model_id: str, models: dict[str, dict], depth: int = 0) -> bool:
    model = models.get(model_id)
    if model is None or depth > MAX_PARENT_DEPTH:
        return False
    if model.get("elements"):
        return True
    parent = model.get("parent")
    return isinstance(parent, str) and _has_elements(_qualified(parent, model_id.split(":")[0]), models, depth + 1)


def model_textures(models: dict[str, dict]) -> set[str]:
    """Item textures (``assets/<ns>/textures/item/<path>.png``) mapped by a model that has elements.

    Block textures are left out on purpose: stairs, slabs and fences have elements too, but their texture is a seamless tile.
    """
    found: set[str] = set()
    for model_id, model in models.items():
        if not _has_elements(model_id, models):
            continue
        namespace = model_id.split(":")[0]
        for value in (model.get("textures") or {}).values():
            if isinstance(value, str) and not value.startswith("#"):
                path = _texture_path(value, namespace)
                if "/textures/item/" in path:
                    found.add(path)
    return found


def companion_layers(textures: set[str], sizes: dict[str, tuple[int, int]]) -> set[str]:
    """Same-folder, same-size layers (``_e``, ``_glow``...) of the model textures in ``textures``."""
    found: set[str] = set()
    for path in textures:
        size = sizes.get(path)
        if size is None or min(size) < MIN_COMPANION_SIDE:
            continue
        stem = path[: -len(".png")]
        for suffix in COMPANION_SUFFIXES:
            companion = f"{stem}{suffix}.png"
            if sizes.get(companion) == size:
                found.add(companion)
    return found


def geckolib_textures(geometries: dict[tuple[str, str], tuple[int, int]], sizes: dict[str, tuple[int, int]]) -> set[str]:
    """Item textures that GeckoLib models of the same mod are likely to use (name tokens and texture size match)."""
    found: set[str] = set()
    for path, size in sizes.items():
        parts = path.split("/")
        if len(parts) != 5 or parts[2] != "textures" or parts[3] != "item":
            continue
        tokens = set(parts[4][: -len(".png")].split("_"))
        for (namespace, name), dimensions in geometries.items():
            if namespace == parts[1] and size == dimensions and set(name.split("_")) <= tokens:
                found.add(path)
    return found


def _geometry_size(document: dict) -> tuple[int, int] | None:
    try:
        description = document["minecraft:geometry"][0]["description"]
        return int(description["texture_width"]), int(description["texture_height"])
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def read_jars(jars_dir: Path) -> tuple[dict[str, dict], dict[str, tuple[int, int]], dict[tuple[str, str], tuple[int, int]]]:
    """Models, PNG sizes and GeckoLib geometry sizes of every jar of ``jars_dir``."""
    models: dict[str, dict] = {}
    sizes: dict[str, tuple[int, int]] = {}
    geometries: dict[tuple[str, str], tuple[int, int]] = {}
    for jar in sorted(jars_dir.glob("*.jar")):
        try:
            archive = zipfile.ZipFile(jar)
        except zipfile.BadZipFile:
            continue
        with archive:
            for name in archive.namelist():
                parts = name.split("/")
                if len(parts) < 4 or parts[0] != "assets":
                    continue
                if name.endswith(".png") and parts[2] == "textures":
                    with archive.open(name) as stream:
                        size = png_size(stream.read(PNG_HEADER_BYTES))
                    if size:
                        sizes[name] = size
                elif name.endswith(".json") and parts[2] in ("models", "geo"):
                    try:
                        document = json.loads(archive.read(name))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    if not isinstance(document, dict):
                        continue
                    if parts[2] == "geo" and name.endswith(".geo.json"):
                        dimensions = _geometry_size(document)
                        if dimensions:
                            geometries[(parts[1], parts[-1][: -len(".geo.json")])] = dimensions
                    elif parts[2] == "models":
                        models[f"{parts[1]}:{'/'.join(parts[3:])[: -len('.json')]}"] = document
    return models, sizes, geometries


def find_uv_model_textures(jars_dir: Path) -> list[str]:
    """Sorted ``assets/<ns>/textures/<path>.png`` of every texture that is the skin of a 3D model."""
    models, sizes, geometries = read_jars(jars_dir)
    direct = model_textures(models)
    return sorted(direct | companion_layers(direct, sizes) | geckolib_textures(geometries, sizes))


@lru_cache(maxsize=4)
def _manifest(path: Path) -> frozenset[str]:
    if not path.is_file():
        return frozenset()
    return frozenset(json.loads(path.read_text(encoding="utf-8")))


def is_uv_model_texture(relative_path: Path, manifest: Path = DEFAULT_MANIFEST) -> bool:
    """True when ``relative_path`` (``assets/<ns>/textures/...``) is listed as a model skin in the manifest."""
    return relative_path.as_posix() in _manifest(manifest)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jars-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    found = find_uv_model_textures(args.jars_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=0) + "\n", encoding="utf-8")
    print(f"{len(found)} model skins written to {args.output}")


if __name__ == "__main__":
    main()
